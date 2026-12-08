#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gguf_skill_bench.py — анализ возможностей GGUF-моделей и подбор модели под
профиль llama-runner (root / auto / author / coder / deep).

Режимы:
1) без --profile: общий анализ всех моделей из каталогов + сводка лучших
   кандидатов на каждый профиль llama-runner;
2) --profile NAME: прогон задач, релевантных профилю, с серверными
   аргументами этого профиля из конфига llama-runner, ранжирование и
   готовая рекомендация (recommendation.json + фрагмент конфига).

Скорость измеряется llama-bench (pp512/tg128, JSON-вывод) ДО старта сервера.
Кодинг проверяется на Go (скрытые тесты, -race) и HTML (структурный грейдер).

Запуск:
./gguf_skill_bench.py --self-test
./gguf_skill_bench.py --list-tasks
./gguf_skill_bench.py ~/GGUF
./gguf_skill_bench.py ~/GGUF ~/more-models --quick --limit 3
./gguf_skill_bench.py ~/GGUF --profile coder
./gguf_skill_bench.py ~/GGUF --profile auto --runner-config /path/config.json
./gguf_skill_bench.py ~/GGUF --bench-bin ~/.local/bin/llama-bench
./gguf_skill_bench.py ~/GGUF --reasoning on --reasoning-budget 4096
LLAMA_EXTRA_ARGS="-c 32768 --parallel 1 --reasoning off" ./gguf_skill_bench.py ~/GGUF
"""
import argparse, atexit, datetime, errno, hashlib, json, os, platform, re, shlex, shutil, signal, socket
import statistics, struct, subprocess, sys, tempfile, textwrap, time, urllib.error, urllib.request
from html.parser import HTMLParser
from pathlib import Path

# Дисциплина версий (ISSUES #5): если диф тронул TASKS/FIXTURES/промпты/грейдеры —
# VERSION обязательна к bump'у. Автоматизация через self-test не сделана (решение):
# эпохи прогонов различает script_sha в fingerprint (ISSUES #2), а VERSION —
# декларативная метка для человека. 1.3: --task/--cat-фильтр, calls_detail в
# agent-транскриптах, script_sha/git_sha в fingerprint/env, port-lease, sandbox-snapshot.
VERSION = "1.4"
CATEGORIES = ("go", "html", "agent", "needle", "struct", "tools", "plan", "verify", "step", "ru")
SKIP_STATUSES = {"skip"}
INFRA_STATUSES = {"infra_error", "error"}
EXCLUDED_STATUSES = SKIP_STATUSES | INFRA_STATUSES

# Производственные константы (не флаги): детерминированный greedy-прогон.
SEED = 1234
BENCH_PP = 512
BENCH_TG = 128
BENCH_REPS = 2
BENCH_TIMEOUT = 1800
INFRA_RETRIES = 2
INFRA_ABORT = 3
AGENT_MAX_STEPS = 10
AGENT_TIMEOUT = 1800
AGENT_MAX_TOKENS = 1200
REQ_TIMEOUT = 300
REQ_TIMEOUT_MAX = 1800
TOKEN_CAP = 8192
STOP_GRACE = 8
SERVER_LOAD_ATTEMPTS = 8
DEFAULT_SERVER_ARGS = "-c 32768 --parallel 1 --reasoning off"
DEFAULT_RUNNER_CONFIG = "~/.config/llama-runner/config.json"
DEFAULT_BENCH_BIN = "llama-bench"
REASONING_MODES = ("on", "off", "auto")

# Пре-токенизаторы, которых может не быть в бинарнике llama.cpp,
# и совместимые с ними fallback-значения. Ключ — что в GGUF,
# значение — что подставляем через --override-kv.
# Хвост T-050 закрыт (08.12): билд llama.cpp 1.1.1-dev b13042 (9a7997fd5)
# понимает 'qwen4' нативно и в llama-server, и в llama-bench — подмена
# qwen4→qwen35 больше не нужна (проверено живьём: bench pp 2364/tg 86 t/s
# без --override-kv; сервер health 200 + корректный ответ). Оставлено пустым
# на случай новых неизвестных пре-токенизаторов в будущих GGUF.
PRE_TOKENIZER_FALLBACKS = {}

# --- Метаданные GGUF: читаем заголовок сами, без внешних зависимостей ---
# Типы значений GGUF → размер в байтах (0=UINT8 … 12=FLOAT64).
_GGUF_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_GGUF_STRING, _GGUF_ARRAY = 8, 9


def _gguf_u(f, fmt):
    n = struct.calcsize(fmt)
    b = f.read(n)
    if len(b) != n:
        raise ValueError("обрезанный заголовок GGUF")
    return struct.unpack(fmt, b)[0]


def _gguf_str(f, wide):
    n = _gguf_u(f, "<Q" if wide else "<I")
    if n > (1 << 20):
        raise ValueError("подозрительная длина строки GGUF")
    b = f.read(n)
    if len(b) != n:
        raise ValueError("обрезанная строка GGUF")
    return b.decode("utf-8", "replace")


def _gguf_skip(f, t, wide):
    if t == _GGUF_STRING:
        _gguf_str(f, wide)
    elif t in _GGUF_FIXED:
        f.seek(_GGUF_FIXED[t], os.SEEK_CUR)
    elif t == _GGUF_ARRAY:
        et = _gguf_u(f, "<I")
        n = _gguf_u(f, "<Q" if wide else "<I")
        if et in _GGUF_FIXED:
            f.seek(n * _GGUF_FIXED[et], os.SEEK_CUR)   # массивы чисел — просто перепрыгиваем
        else:
            for _ in range(n):
                _gguf_skip(f, et, wide)
    else:
        raise ValueError("неизвестный тип GGUF: %d" % t)


def gguf_metadata_string(path, key, max_kv=4096):
    """Строковое поле метаданных GGUF. Читает только заголовок и останавливается
    на найденном ключе (tokenizer.ggml.pre идёт ДО огромного массива tokens).
    "" — не найдено / не GGUF / битый файл."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return ""
            ver = _gguf_u(f, "<I")
            if ver not in (1, 2, 3):
                return ""
            wide = ver >= 2                       # v1: uint32, v2/v3: uint64
            _gguf_u(f, "<Q" if wide else "<I")    # tensor_count
            nkv = _gguf_u(f, "<Q" if wide else "<I")
            for _ in range(min(nkv, max_kv)):
                k = _gguf_str(f, wide)
                t = _gguf_u(f, "<I")
                if k == key and t == _GGUF_STRING:
                    return _gguf_str(f, wide)
                _gguf_skip(f, t, wide)
    except Exception:
        return ""
    return ""


def _has_kv_key(args, key):
    """Задан ли уже --override-kv именно для этого ключа (обе формы флага)."""
    args = list(args or [])
    for i, a in enumerate(args):
        if a == "--override-kv" and i + 1 < len(args):
            if str(args[i + 1]).startswith(key + "="):
                return True
        elif a.startswith("--override-kv="):
            if a.split("=", 1)[1].startswith(key + "="):
                return True
    return False


def pretokenizer_override_args(model_path, taken=()):
    """Per-model аргументы совместимости из метаданных GGUF.
    Возвращает (args, pre). Пусто, если подмена не нужна или пользователь уже
    задал tokenizer.ggml.pre вручную (LLAMA_EXTRA_ARGS / --server-args).
    Когда llama.cpp начнёт понимать 'qwen4' нативно — просто убери строку
    из PRE_TOKENIZER_FALLBACKS, больше ничего менять не нужно."""
    pre = gguf_metadata_string(model_path, "tokenizer.ggml.pre")
    fb = PRE_TOKENIZER_FALLBACKS.get(pre)
    if not fb or _has_kv_key(taken, "tokenizer.ggml.pre"):
        return [], pre
    return ["--override-kv", "tokenizer.ggml.pre=str:" + fb], pre

def env(n, d=""):
    v = os.environ.get(n)
    return d if v is None or v == "" else v


def env_int(n, d):
    try:
        return int(env(n, str(d)))
    except ValueError:
        return d


class Log:
    quiet = False
    verbose_fails = False

    def say(self, m=""):
        if not self.quiet:
            print(m, flush=True)

    def warn(self, m):
        print("  ⚠ " + m, flush=True)

    def err(self, m):
        print("  ❌ " + m, flush=True)

    def fail(self, m):
        if self.verbose_fails:
            print("    " + m, flush=True)


LOG = Log()


def run_cmd(argv, cwd=None, timeout=60, extra_env=None, input_text=None,
            preexec_fn=None, env=None):
    e = dict(env) if env is not None else dict(os.environ)
    if extra_env:
        e.update(extra_env)
    try:
        p = subprocess.Popen(
            argv, cwd=str(cwd) if cwd else None, env=e,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            stdin=(subprocess.PIPE if input_text is not None else subprocess.DEVNULL),
            start_new_session=True, text=True, errors="replace",
            preexec_fn=preexec_fn)
    except FileNotFoundError:
        return {"rc": 127, "out": "", "err": "не найден: %s" % argv[0], "timeout": False}
    try:
        o, e2 = p.communicate(input=input_text, timeout=timeout)
        return {"rc": p.returncode, "out": o or "", "err": e2 or "", "timeout": False}
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception:
            p.kill()
        try:
            o, e2 = p.communicate(timeout=10)
        except Exception:
            o, e2 = "", ""
        return {"rc": -9, "out": o or "", "err": (e2 or "") + "\n[timeout]", "timeout": True}


def http_json(url, payload=None, timeout=30):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode("utf-8", "replace")
        return json.loads(body) if body.strip() else {}


def http_ok(url, timeout=3):
    try:
        with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return 0


def port_busy(port):
    s = socket.socket(); s.settimeout(0.4)
    try:
        s.connect(("127.0.0.1", port)); return True
    except Exception:
        return False
    finally:
        s.close()


def lease_path(port):
    return Path(tempfile.gettempdir()) / ("gguf-skill-bench.port-%d.lock" % port)


def _pid_alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except OSError as e:
        return e.errno != errno.ESRCH


def acquire_port_lease(port):
    """Lock-файл на порт с pid+argv (ISSUES #4): два одновременных прогона не
    делят один --port. Возвращает (path, None) при успехе либо (None, info
    живого владельца). Stale-лок (мёртвый pid или битый JSON) вытесняется."""
    p = lease_path(port)
    if p.exists():
        try:
            info = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            info = None
        if isinstance(info, dict) and info.get("pid") and _pid_alive(info["pid"]):
            return None, info
        try:
            p.unlink()
        except OSError:
            pass
    payload = {"pid": os.getpid(), "port": port, "argv": list(sys.argv),
               "time": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    try:
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)
        return p, None
    except OSError as e:
        return None, {"pid": "?", "argv": ["ошибка записи лока: %s" % e]}


def release_port_lease(path):
    if not path:
        return
    try:
        info = json.loads(Path(path).read_text(encoding="utf-8"))
        if info.get("pid") == os.getpid():
            Path(path).unlink()
    except Exception:
        pass


def pick_free_port(tries=10):
    """Свободный порт через bind(('', 0)) — для --port 0 (ISSUES #4)."""
    for _ in range(tries):
        s = socket.socket()
        try:
            s.bind(("", 0))
            return s.getsockname()[1]
        except OSError:
            continue
        finally:
            s.close()
    return 0


def mean_std(xs):
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return None, None
    return statistics.fmean(xs), (statistics.pstdev(xs) if len(xs) > 1 else 0.0)


def median(xs):
    xs = [float(x) for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def cmd_text(argv, timeout=15):
    r = run_cmd(argv, timeout=timeout)
    return ((r["out"] or "") + "\n" + (r["err"] or "")).strip()


def collect_env(cfg):
    e = {"timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
         "argv": list(sys.argv), "script_version": VERSION,
         "python": sys.version.split()[0], "platform": platform.platform(),
         "machine": platform.machine(), "cpu_threads": os.cpu_count(),
         "go_version": cmd_text([go_bin(), "version"]) if go_bin() else "",
         "server_bin": shutil.which(cfg.server_bin) or cfg.server_bin,
         "server_version": cmd_text([cfg.server_bin, "--version"])[:500],
         "server_argv": [cfg.server_bin, "-m", "<model.gguf>", "--port", str(cfg.port),
                         "--no-webui", "--alias", "<name>"] + cfg.server_args,
         "bench_bin": cfg.bench_bin or "",
         "runner_config": str(cfg.runner_config) if cfg.runner_config else "",
         "profile": cfg.profile or "", "gpu": "", "driver": "",
         "script_sha": script_sha()}
    e.update(git_info())
    if shutil.which("nvidia-smi"):
        r = run_cmd(["nvidia-smi", "--query-gpu=name,driver_version",
                     "--format=csv,noheader"], timeout=10)
        parts = [x.strip() for x in (r["out"] or "").strip().splitlines()[0].split(",")] \
            if r["out"].strip() else []
        if len(parts) >= 2:
            e["gpu"], e["driver"] = parts[0], parts[1]
    return e


# ============================ Флаги сервера и конфиг llama-runner ============================
class ServerFeatures:
    """Один раз читаем --help и проверяем наличие флагов."""
    def __init__(self, bin_path):
        r = run_cmd([bin_path, "--help"], timeout=30)
        self.help = (r["out"] or "") + (r["err"] or "")

    def has(self, flag):
        if not self.help.strip():
            return True  # не смогли проверить — не режем
        return bool(re.search(r"(^|[\s,])%s([\s,=]|$)" % re.escape(flag), self.help, re.M))


def _is_value(tok):
    return not tok.startswith("-") or bool(re.match(r"^-\d", tok))


def filter_server_args(args, has):
    """Вырезает неизвестные флаги вместе со значениями. has(flag)->bool."""
    out, dropped, i = [], [], 0
    while i < len(args):
        a = args[i]
        if a.startswith("-") and not re.match(r"^-\d", a):
            flag = a.split("=", 1)[0]
            if has(flag):
                out.append(a)
                if "=" not in a and i + 1 < len(args) and _is_value(args[i + 1]):
                    out.append(args[i + 1]); i += 1
            else:
                dropped.append(flag)
                if "=" not in a and i + 1 < len(args) and _is_value(args[i + 1]):
                    i += 1
        else:
            out.append(a)
        i += 1
    return out, dropped

def args_ctx(args):
    """Оценка общего ctx из аргументов сервера (-c / --ctx-size)."""
    c = 4096
    for i, a in enumerate(args):
        v = None
        if a in ("-c", "--ctx-size") and i + 1 < len(args):
            v = args[i + 1]
        elif a.startswith(("-c=", "--ctx-size=")):
            v = a.split("=", 1)[1]
        if v:
            try:
                c = int(v)
            except ValueError:
                pass
    return c


def flag_value(args, flag):
    """Значение флага из списка аргументов (обе формы: '--flag v' и '--flag=v').
    При нескольких вхождениях побеждает ПОСЛЕДНЕЕ — как в llama-server.
    None — флага нет или у него нет значения."""
    out, i = None, 0
    args = list(args or [])
    while i < len(args):
        a = args[i]
        if a == flag:
            if i + 1 < len(args) and _is_value(args[i + 1]):
                out = args[i + 1]; i += 1
            else:
                out = ""
        elif a.startswith(flag + "="):
            out = a.split("=", 1)[1]
        i += 1
    return out


def set_flag_value(args, flag, value):
    """Устанавливает значение флага, вычищая ВСЕ прежние вхождения (обе формы).
    Дубли не оставляем: полагаться на «последний выигрывает» нельзя — профиль,
    DEFAULT_SERVER_ARGS и CLI могут дать три разных --reasoning."""
    out, i, placed = [], 0, False
    args = list(args or [])
    while i < len(args):
        a = args[i]
        if a == flag:
            if not placed:
                out.extend([flag, str(value)]); placed = True
            i += 1
            if i < len(args) and _is_value(args[i]):
                i += 1
            continue
        if a.startswith(flag + "="):
            if not placed:
                out.extend([flag, str(value)]); placed = True
            i += 1
            continue
        out.append(a); i += 1
    if not placed:
        out.extend([flag, str(value)])
    return out


def reasoning_extra_tokens(args):
    """Сколько токенов добавить к бюджету КАЖДОГО запроса, чтобы thinking
    не съел ответ. Читает итоговые аргументы сервера (профиль + CLI + дефолт).
    0 — размышление выключено, бюджет не задан, 0 (отключён) или -1 (без лимита:
    величина неизвестна, полагаться не на что)."""
    mode = (flag_value(args, "--reasoning") or "off").strip().lower()
    if mode == "off":
        return 0
    try:
        n = int(str(flag_value(args, "--reasoning-budget")))
    except (TypeError, ValueError):
        return 0
    return n if n > 0 else 0

OFFLOAD_FLAGS = {"-ngl", "--n-gpu-layers", "--gpu-layers", "-ncmoe", "--n-cpu-moe",
                 "--cpu-moe", "-cmoe"}


def has_offload_flag(args):
    return any(a.split("=", 1)[0] in OFFLOAD_FLAGS for a in args)


def load_runner_profiles(path):
    """config.json llama-runner → (root, {name: merged_profile}).
    Профиль наследует корневую секцию (как cli.ApplyFileConfig: профиль
    перекрывает корень поле за полем). root — корень без ключа profiles.
    Бросает OSError/ValueError при недоступном или битом файле."""
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("конфиг llama-runner должен быть JSON-объектом")
    root = {k: v for k, v in data.items() if k != "profiles"}
    out = {}
    for name, p in (data.get("profiles") or {}).items():
        merged = dict(root); merged.update(p or {}); merged.pop("profiles", None)
        out[name] = merged
    return root, out


def profile_server_args(merged):
    """Поля профиля → аргументы llama-server (порт cli.BuildServerArgs,
    значимые для теста поля). Шаблон чата добавляется отдельно per-model
    (template_arg), т.к. зависит от имени GGUF."""
    args = []

    def put(flag, key, default=None):
        v = merged.get(key, default)
        if v not in (None, ""):
            args.extend([flag, str(v)])

    put("-c", "c"); put("-b", "b"); put("-ub", "ub"); put("-fa", "fa")
    put("--parallel", "parallel", "1")
    put("--tools", "tools", "all")
    put("--temp", "temp"); put("--top-p", "topP")
    put("--cache-type-k", "cacheTypeK"); put("--cache-type-v", "cacheTypeV")
    put("--reasoning", "reasoning"); put("--reasoning-budget", "reasoningBudget")
    put("--fit", "fit"); put("-lv", "logVerbosity"); put("-ngl", "ngl")
    put("--mmproj", "mmproj")
    if merged.get("jinja", True):
        args.append("--jinja")
    return args


def resolve_chat_template(raw, model_path, fallback):
    """Порт cli.ResolveChatTemplate: 'auto' + qwen в имени файла → fallback,
    иначе embedded-шаблон GGUF; любое другое значение — как есть."""
    if raw != "auto":
        return raw or ""
    if "qwen" in Path(str(model_path)).name.lower():
        return fallback or ""
    return ""


def template_arg(merged, model_path):
    """Аргумент --chat-template-file для конкретной модели (или []).
    Автовыбранный шаблон, которого нет на диске, тихо отбрасывается —
    ровно как ValidateTemplatePath в llama-runner."""
    raw = resolve_chat_template(merged.get("chatTemplate", "auto"),
                                model_path, merged.get("chatTemplateFallback", ""))
    if not raw:
        return []
    p = Path(raw).expanduser()
    if p.is_file():
        return ["--chat-template-file", str(p)]
    LOG.warn("шаблон %s не найден — использую встроенный в GGUF" % p)
    return []


def catalog_from_profiles(profs):
    """Порт app.catalogModels: per-slot контекст = c // parallel."""
    out = []
    for name, m in profs.items():
        try:
            ctx = int(str(m.get("c", "0"))); par = max(1, int(str(m.get("parallel", "1"))))
        except ValueError:
            ctx, par = 0, 1
        out.append({"alias": m.get("alias") or name,
                    "description": m.get("description", ""),
                    "context": ctx // par if ctx else 0, "parallel": par})
    return sorted(out, key=lambda x: x["alias"])


# ============================ Контракты llama-runner ============================
# Дословные порты internal/planner, internal/preflight, internal/orchestrator.
# Пин версии: при обновлении llama-runner сверить строки и поднять RUNNER_PIN.
RUNNER_PIN = "1.11.4"
MAX_STEPS = 32                 # planner/plan.go
PLANNER_MAX_TOKENS = 4096      # planner/planner.go defaultMaxTokens
PLANNER_REPAIRS = 1            # planner/planner.go maxRepairs
SUMMARY_MIN_RUNES = 40         # orchestrator/step.go
SUMMARY_CAP = 300
ARTIFACT_CAP = 4096
ARTIFACT_SAMPLE = 512
PRIOR_CAP = 8                  # orchestrator.go priorContextCap

DANGEROUS_PATTERNS = ["rm -rf", "sudo", "git push", "git reset --hard",
                      "mkfs", "dd if=", "shutdown", "reboot"]
SHELL_BUILTINS = {
    "test", "[", "]", "echo", "printf", "cd", "true", "false", "read", "set",
    "export", "local", "eval", "exec", "shift", "trap", "umask", "unset",
    "wait", "return", "break", "continue", "if", "then", "else", "fi", "for",
    "while", "do", "done", "case", "esac", "!", "{", "}", "(", ")", ":",
    ".", "source",
}

PLANNER_RULES = r"""
Rules:
- Assign every step to one alias from the list; pick the model whose description fits the step.
- Only one model is loaded at a time and switching is expensive: group steps by model, do not alternate models step by step.
- "parallel" is the hard limit of agents running at once on that model; steps on the same model may run in parallel only if independent.
- Express ordering with depends_on; steps without dependencies may run in parallel.
- Roles are adaptive: architect, coder, tester, reviewer, researcher, author, editor, ...
- Every step must name a verifiable artifact (file, report, test). The "verify" field must be an executable shell command — the executor runs it with sh -c and the step passes only if it exits 0. Natural-language descriptions are NOT executable and will fail.
- The "artifact" field MUST be exactly ONE relative file path from the project root (e.g. "binary_search.go"), never several paths joined by "and"/",", never a directory, never an absolute path. Several deliverables = several steps.
- A design document (design.md, architecture notes) is PROSE: its verify checks sections/structure/content (e.g. grep for headings), NOT code markers like "func X(" — code belongs to implementation steps.
- When project context is given, use its languages, paths and suggested verify commands; never invent a toolchain the project does not have.
- Match the verify command to the task's language and tooling. Read the goal and the project context: file extensions (.go/.py/.rs/.ts), explicit language mentions ("in Go", "in Python"), imports. Never emit "go build"/"go test" for a non-Go task, "python -m pytest" for a non-Python task, etc. If the language is not stated and cannot be inferred, prefer a language-neutral check: "test -f X && wc -l X" or "grep -qE 'pattern' X".
- Language-specific verify examples: Go — "go build ./... && go test ./..."; Python — "python -m pytest -q" or "python3 script.py"; Rust — "cargo build && cargo test"; TypeScript/JS — "npm test" or "npx tsc --noEmit"; shell — "bash -n script.sh"; C/C++ — "make && make test". Pick ONE that matches the task.
- Non-code tasks (README, technical writing, research reports, fiction) still need an executable verify that checks CONTENT and returns non-zero when the content is wrong or missing. Examples: "grep -qE '^#+ Chapter [0-9]' book.md", "test -s report.md && grep -qE '^## Conclusion' report.md", "test \"$(wc -l < README.md)\" -ge 30", "test \"$(wc -w < story.txt)\" -ge 400". Do NOT invent a build command for a prose artifact, and do NOT use bare "wc -l FILE" / "wc -w FILE" — they print a number and exit 0 regardless of its value, so they prove nothing.
- Match the artifact FORMAT: markdown headings ("^#") belong to .md files only; plain .txt prose has NO headings — verify .txt by word/line counts and content words, never by "grep '^#'".
- If the goal names a QUANTITY ("500 words", "at least N lines", "N sections", "1000-word article"), the verify MUST enforce it numerically: test "$(wc -w < story.txt)" -ge 400 (allow ~20% slack), NOT "wc -w story.txt". Same for lines: test "$(wc -l < README.md)" -ge 30. A bare "wc -w" / "wc -l" exits 0 no matter what the count is and proves nothing.
- awk and grep-pipelines: awk exits 0 even when its pattern matches nothing, so "wc -w < X | awk '$1 >= 400'" always passes. Use "test \"$(wc -w < X)\" -ge 400" (test propagates the comparison) or "grep -qE '^(4[0-9]{2}|5[0-9]{2}|600)$'" (grep -q propagates: 0 on match, 1 on no match). If you must use awk, make it explicit: "awk '{ exit ($1 >= 400) ? 0 : 1 }'".
- All paths in "verify" MUST be relative to the project working directory (e.g. "grep -q pattern src/file.go", "test -s report.md"). Absolute paths like /tmp/proj/... are REJECTED by the sandbox. The "dir:" line in the project context is only informational — never copy it into commands.
- Verify CONTENT, not just existence: a bare "test -f X" proves nothing — pair it with a content check ("grep -qE 'func BinarySearch\\(nums \\[\\]int, target int\\) int' binary_search.go", "grep -q '^def binary_search' search.py", "test -s book.md && grep -qE '^# Chapter' book.md").
- Never mask the exit code: no "| head", no "| tail", no "|| true", no "|| (fallback that only checks file existence)". The last command's status is the verdict.
- If a later step must fix problems found by a review step, the review step must NOT fail its verify on failing tests: it writes its findings to a report file and its verify only checks that the report exists (e.g. "test -s review-report.md"); the fix step depends on the review step and reads that report file.
- If the task names several deliverables ("function and tests", "design and implementation", "README and examples"), emit one step per deliverable with depends_on — do not merge them into a single step.
- Keep goals short and concrete. At most @MAX_STEPS@ steps.
Answer with JSON only — no prose, no markdown fences:
{"summary":"...","steps":[{"id":"1","role":"coder","goal":"...","alias":"...","depends_on":[],"artifact":"...","verify":"..."}]}
"""


def planner_system(models, planner_alias, project=""):
    """Порт planner/prompt.go systemPrompt: каталог сортируется по alias."""
    ms = sorted(models, key=lambda m: m["alias"])
    b = ("You are the planning model of a local multi-model runner.\n"
         "Decompose the user's task into steps that other local models will execute.\n"
         "Available models (alias | description | context per agent | parallel slots):\n")
    for m in ms:
        desc = m.get("description") or "no description"
        ctx = str(m["context"]) if m.get("context", 0) > 0 else "unknown"
        par = str(m["parallel"]) if m.get("parallel", 0) > 0 else "unknown"
        mark = " (this planner)" if m["alias"].lower() == planner_alias.lower() else ""
        b += "- %s%s | %s | %s | %s\n" % (m["alias"], mark, desc, ctx, par)
    if project:
        b += "\nProject context (detected from the working directory):\n" + project
        if not project.endswith("\n"):
            b += "\n"
    b += PLANNER_RULES.replace("@MAX_STEPS@", str(MAX_STEPS))
    return b


def repair_prompt(err):
    return ("Your answer is not a valid plan: " + str(err) +
            "\nReturn the corrected plan as JSON only, with the same schema. "
            "No prose, no markdown fences.")


def runner_extract_json(s):
    """Порт plan.go extractJSON."""
    s = (s or "").strip()
    if s.startswith("```"):
        i = s.find("\n")
        if i >= 0:
            s = s[i + 1:]
        j = s.rfind("```")
        if j >= 0:
            s = s[:j]
        s = s.strip()
    start = next((i for i, c in enumerate(s) if c in "{["), -1)
    if start < 0:
        return ""
    closer = "}" if s[start] == "{" else "]"
    end = s.rfind(closer)
    if end <= start:
        return ""
    return s[start:end + 1]


def _plan_step(d):
    if not isinstance(d, dict):
        raise ValueError("step is not an object")
    s = {}
    for k in ("id", "role", "goal", "alias", "artifact", "verify"):
        v = d.get(k, "")
        if v is None:
            v = ""
        if not isinstance(v, str):
            raise ValueError("field %s is not a string" % k)
        s[k] = v
    deps = d.get("depends_on") or []
    if not isinstance(deps, list) or any(not isinstance(x, str) for x in deps):
        raise ValueError("depends_on is not a string array")
    s["depends_on"] = list(deps)
    return s


def parse_plan(reply):
    """Порт plan.go Parse. Возвращает (plan|None, error|None), тексты ошибок EN."""
    body = runner_extract_json(reply)
    if not body:
        return None, "no JSON found in the model reply"
    try:
        raw = json.loads(body)
    except Exception as e:
        return None, "failed to parse the plan JSON: %s" % e
    try:
        if isinstance(raw, list):
            steps, summary = [_plan_step(d) for d in raw], ""
        elif isinstance(raw, dict):
            summary = raw.get("summary") or ""
            if not isinstance(summary, str):
                raise ValueError("summary is not a string")
            steps = [_plan_step(d) for d in (raw.get("steps") or [])]
        else:
            raise ValueError("not an object or array")
    except ValueError as e:
        return None, "failed to parse the plan JSON: %s" % e
    return {"summary": summary, "steps": steps}, None


def order_plan(plan):
    """Порт plan.go Order: детерминированный topo."""
    steps = plan.get("steps") or []
    done, out = set(), []
    while len(out) < len(steps):
        progress = False
        for s in steps:
            if s["id"] in done:
                continue
            if all(d in done for d in s["depends_on"]):
                done.add(s["id"]); out.append(s); progress = True
                break
        if not progress:
            return None, "the plan dependencies form a cycle"
    return out, None


def validate_plan(plan, catalog):
    """Порт plan.go Validate: нормализует на месте, возвращает error|None."""
    steps = plan.get("steps") or []
    if not steps:
        return "the plan contains no steps"
    if len(steps) > MAX_STEPS:
        return "%d steps exceed the limit of %d" % (len(steps), MAX_STEPS)
    canonical = {a.strip().lower(): a for a in catalog}
    plan["summary"] = (plan.get("summary") or "").strip()
    ids = set()
    for i, s in enumerate(steps):
        for k in ("id", "role", "goal", "alias", "artifact", "verify"):
            s[k] = s[k].strip()
        if not s["id"]:
            return "step %d: empty id" % (i + 1)
        if s["id"] in ids:
            return 'duplicate step id "%s"' % s["id"]
        ids.add(s["id"])
        for f in ("role", "goal", "alias"):
            if not s[f]:
                return 'step "%s": field %s is empty' % (s["id"], f)
        want = canonical.get(s["alias"].lower())
        if want is None:
            return 'step "%s": alias "%s" is not in the catalog' % (s["id"], s["alias"])
        s["alias"] = want
    for s in steps:
        seen, deps = set(), []
        for d in s["depends_on"]:
            d = d.strip()
            if not d or d in seen:
                continue
            if d == s["id"]:
                return 'step "%s" depends on itself' % s["id"]
            if d not in ids:
                return 'step "%s": dependency "%s" is not in the plan' % (s["id"], d)
            seen.add(d); deps.append(d)
        s["depends_on"] = deps
    _, err = order_plan(plan)
    return err


def _tail_line(s):
    s = (s or "").strip()
    i = s.rfind("\n")
    return s[i + 1:] if i >= 0 else s


def _pf_command_name(seg):
    fields = seg.split()
    if not fields:
        return ""
    w = fields[0]
    if any(c in w for c in "$=/.'\"(){}[]`"):
        return ""
    if any(c in w for c in "0123456789"):
        return ""
    if w in SHELL_BUILTINS:
        return ""
    return w


def preflight_plan(plan, workdir):
    """Порт preflight.go Check. sh -n ничего не исполняет."""
    findings = []
    absdir = os.path.abspath(str(workdir))

    def add(sid, sev, msg):
        findings.append({"step": sid, "severity": sev, "message": msg})

    for s in plan.get("steps") or []:
        verify = (s.get("verify") or "").strip()
        if verify:
            r = run_cmd(["sh", "-n", "-c", verify], cwd=absdir, timeout=10)
            if r["rc"] != 0:
                detail = _tail_line((r["out"] or "") + (r["err"] or "")) or ("exit %s" % r["rc"])
                add(s["id"], "error", 'verify "%s": syntax error: %s' % (verify, detail))
            seen = set()
            # T-050: '|' внутри кавычек — regex-alternation (grep -qE 'a|b'),
            # не пайп; маскируем quoted-фрагменты перед сегментацией.
            verify_unquoted = re.sub(r"'[^']*'", "''", verify)
            verify_unquoted = re.sub(r'"[^"]*"', '""', verify_unquoted)
            for seg in re.split(r"&&|\|\||[;|\n]", verify_unquoted):
                name = _pf_command_name(seg)
                if not name or name in seen:
                    continue
                seen.add(name)
                if not shutil.which(name):
                    add(s["id"], "error",
                        'verify "%s": command "%s" not found in PATH' % (verify, name))
        a = s.get("artifact") or ""
        if a and looks_like_path(a):
            p = a if os.path.isabs(a) else os.path.join(absdir, a)
            rel = os.path.relpath(p, absdir)
            if rel == ".." or rel.startswith(".." + os.sep):
                add(s["id"], "warning", 'artifact "%s" is outside the working directory' % a)
        low = verify.lower()
        for p in DANGEROUS_PATTERNS:
            if p in low:
                add(s["id"], "warning",
                    'verify "%s" contains a dangerous command (%s)' % (verify, p))
    errs = [f["message"] for f in findings if f["severity"] == "error"]
    return {"findings": findings,
            "err": ("the plan failed preflight: " + "; ".join(errs)) if errs else None}


def looks_like_path(s):
    return not any(c in (s or "") for c in " \t\n")


def step_prompt(task, step, prior=""):
    """Порт orchestrator/step.go stepPrompt (дословно)."""
    b = "You are one agent in an automated pipeline that executes a plan step by step.\n"
    b += "Overall task:\n" + task + "\n"
    b += "Your step:\n"
    b += "- role: " + step.get("role", "") + "\n"
    b += "- goal: " + step.get("goal", "") + "\n"
    if step.get("artifact"):
        b += "- artifact to produce: " + step["artifact"] + "\n"
    if step.get("verify"):
        b += "- it will be verified by: " + step["verify"] + "\n"
    if prior:
        b += "\n" + prior
    b += "\nDo exactly this step, working in the current directory. "
    b += "When done, print one short paragraph: what you changed and where the artifact is.\n"
    return b


def read_artifact(artifact, workdir):
    if not artifact or not looks_like_path(artifact):
        return ""
    p = artifact if os.path.isabs(artifact) else os.path.join(str(workdir), artifact)
    if not os.path.isfile(p):
        return ""
    try:
        with open(p, "rb") as f:
            buf = f.read(ARTIFACT_CAP + 1)
    except OSError:
        return ""
    if b"\0" in buf[:ARTIFACT_SAMPLE]:
        return ""
    if len(buf) > ARTIFACT_CAP:
        return buf[:ARTIFACT_CAP].decode("utf-8", "replace") + "…"
    return buf.decode("utf-8", "replace")


def prior_block(priors, workdir):
    if not priors:
        return ""
    b = "Completed steps this one depends on (oldest first):\n"
    for r in priors:
        st = r["step"]
        status = "done" if r.get("ok") else "failed"
        b += "\n[step %s] role: %s | model: %s | status: %s\n" % (
            st["id"], st["role"], r.get("alias", ""), status)
        b += "goal: %s\n" % st["goal"]
        a = st.get("artifact") or ""
        if a:
            if looks_like_path(a):
                b += "artifact: %s\n" % a
                content = read_artifact(a, workdir)
                if content:
                    b += "--- begin artifact %s ---\n%s\n--- end artifact %s ---\n" % (
                        a, content, a)
            else:
                b += "artifact (description, NOT a file path): %s\n" % a
        if r.get("ok"):
            if r.get("output"):
                b += "summary: %s\n" % r["output"]
        elif r.get("err"):
            b += "error: %s\n" % r["err"]
    return b


def cap_runes(s, n):
    s = s or ""
    return s[:n] + "…" if len(s) > n else s


def retry_block(attempt, max_retries, prev):
    b = "Previous attempt of this step FAILED. This is retry %d of %d.\n" % (attempt, max_retries)
    b += "Failure: " + cap_runes(prev.get("err") or "", 1200) + "\n"
    if prev.get("output"):
        b += "Your previous summary: " + cap_runes(prev["output"], 600) + "\n"
    b += ("Fix that specific problem. Keep the work already done, do not start over,\n"
          "and do not change the verification command.\n")
    return b


def _split_paragraphs(s):
    s = (s or "").replace("\r\n", "\n")
    out, cur = [], []
    for line in s.split("\n"):
        if not line.strip():
            if cur:
                out.append("\n".join(cur)); cur = []
        else:
            cur.append(line)
    if cur:
        out.append("\n".join(cur))
    return out


def runner_summary(s):
    paras = _split_paragraphs(s)
    if not paras:
        return ""
    pick = " ".join(paras[-1].split())
    for p in reversed(paras):
        line = " ".join(p.split())
        if len(line) >= SUMMARY_MIN_RUNES:
            pick = line
            break
    return pick[:SUMMARY_CAP] + "…" if len(pick) > SUMMARY_CAP else pick


def pick_summary(stdout, stderr):
    return runner_summary(stdout) or runner_summary(stderr)


# ============================ safe_sh ============================
SAFE_ALLOW = {"test", "[", "echo", "printf", "cat", "ls", "head", "tail", "wc", "grep",
              "awk", "sed", "sort", "uniq", "tr", "cut", "mkdir", "cp", "mv", "touch",
              "find", "go", "python3", "sh", "bash"}


def ensure_shim(shim_dir):
    shim = Path(shim_dir); shim.mkdir(parents=True, exist_ok=True)
    for name in sorted(SAFE_ALLOW):
        src = shutil.which(name)
        dst = shim / name
        if src and not dst.exists():
            try:
                os.symlink(src, dst)
            except OSError:
                pass
    return str(shim)


def _safe_static(cmd, depth=0):
    if depth > 4:
        return "substitution too deep"
    low = cmd.lower()
    for p in DANGEROUS_PATTERNS:
        if p in low:
            return "dangerous pattern: %s" % p
    try:
        toks = shlex.split(cmd, posix=True)
    except ValueError:
        toks = cmd.split()
    for t in toks:
        if t.startswith("/"):
            return "absolute path: %s" % t
        if ".." in Path(t).parts:
            return "parent traversal: %s" % t
    inner = re.findall(r"\$\((.*?)\)", cmd, re.S) + re.findall(r"`([^`]*)`", cmd)
    outer = re.sub(r"\$\(.*?\)", " ", cmd, flags=re.S)
    outer = re.sub(r"`[^`]*`", " ", outer)
    outer = re.sub(r"'[^']*'", "''", outer)
    outer = re.sub(r'"[^"]*"', '""', outer)
    # T-050: '2>&1' — редирект fd, не пайп/разделитель; маскируем до сегментации,
    # иначе '1' попадает в позицию команды ("command not allowed: 1").
    outer = re.sub(r"\d*>&\d+", " ", outer)
    outer = re.sub(r"\d*>>?\s*\S+", " ", outer)
    for seg in re.split(r"&&|\|\||[;|&\n]", outer):
        f = seg.split()
        if not f:
            continue
        w = f[0]
        if w in SAFE_ALLOW or w in SHELL_BUILTINS:
            continue
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", w):
            continue
        return "command not allowed: %s" % w
    for s in inner:
        why = _safe_static(s, depth + 1)
        if why:
            return why
    return None


def safe_sh(cmd, cwd, shim, timeout=15, extra_env=None, fsize_mb=8, cpu_s=10):
    cmd = (cmd or "").strip()
    if not cmd:
        return {"rc": -1, "out": "", "err": "empty command", "timeout": False,
                "rejected": "empty command"}
    why = _safe_static(cmd)
    if why:
        return {"rc": -1, "out": "", "err": why, "timeout": False, "rejected": why}
    # T-050: LC_ALL=C ломает многобайтовые bracket-выражения grep ([Уу] по
    # кириллице в C-локали = байты, не символы) — UTF-8 локаль обязательна.
    e = {"PATH": str(shim), "HOME": str(cwd), "LC_ALL": "C.UTF-8", "LANG": "C.UTF-8",
         "TMPDIR": str(cwd)}
    if extra_env:
        e.update(extra_env)

    def limits():
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 2))
            resource.setrlimit(resource.RLIMIT_FSIZE,
                               (fsize_mb * 1024 * 1024, fsize_mb * 1024 * 1024))
        except Exception:
            pass

    sh = shutil.which("sh") or "/bin/sh"
    r = run_cmd([sh, "-c", cmd], cwd=cwd, timeout=timeout, env=e, preexec_fn=limits)
    r["rejected"] = None
    return r


# ============================ Категория verify ============================
VERIFY_HDR = (
    "You write the verify command for one step of an automated plan. The executor runs it "
    "with sh -c in the step's working directory; the step passes only if it exits 0.\n"
    "Output ONLY the command itself: one line, no prose, no markdown fences.\n"
    "Rules: enforce quantities numerically (test \"$(wc -l < X)\" -ge N, never bare wc); "
    "verify CONTENT, not just existence; never mask the exit code (no \"|| true\", "
    "\"| head\", \"| tail\"); awk must exit explicitly; match the task's toolchain.\n"
    "Go: \"go test ./...\" exits 0 even when the package has NO test files. If the goal "
    "requires tests to EXIST and pass, also check presence, e.g. "
    "\"ls *_test.go >/dev/null 2>&1 && go test ./...\" or \"grep -l 'func Test' *_test.go >/dev/null && go test ./...\".\n"
    "All paths MUST be relative to the working directory; absolute paths (e.g. /tmp/...) "
    "are REJECTED by the sandbox. If you need a scratch file, create it in the current "
    "directory (e.g. > .tests.txt), never in /tmp.\n"
)

_V_GO_MOD = "module verifyfx\ngo 1.21\n"
_V_SUM_GOOD = ("package sum\nfunc Sum(xs []int) int {\n\tt := 0\n"
               "\tfor _, x := range xs { t += x }\n\treturn t\n}\n")
_V_SUM_RED = ("package sum\nfunc Sum(xs []int) int {\n\tt := 0\n"
              "\tfor i := 1; i < len(xs); i++ { t += xs[i] }\n\treturn t\n}\n")
_V_SUM_BROKEN = "package sum\nfunc Sum(xs []int) int {\n"
_V_SUM_TEST = ('package sum\nimport "testing"\n'
               'func TestSum(t *testing.T) {\n'
               '\tif Sum([]int{1, 2, 3}) != 6 { t.Fatal("sum") }\n}\n')


def _lines_doc(n, sections=True, topic=None):
    # T-050: good-фикстур должен удовлетворять ТРЕБОВАНИЮ ЗАДАЧИ (разделы об
    # установке/использовании), иначе корректная verify-команда модели не может
    # пройти на good — disc=0 был дефектом фикстуры, не модели.
    head = "# Title\n"
    if sections:
        # T-050: модели пишут verify под английские заголовки (## Installation/## Usage) —
        # промпт не задаёт язык заголовков; good-фикстур содержит оба варианта,
        # чтобы корректная verify-команда проходила на good при любом языке.
        head += ("## Installation\nИнструкции по установке.\n"
                 "## Usage\nПримеры использования.\n"
                 "## Установка\nСм. Installation.\n"
                 "## Использование\nСм. Usage.\n")
    used = head.count("\n")
    word = ("line %d" if not topic else topic + " note %d")
    return head + "".join((word + "\n") % i for i in range(max(0, n - used)))


def _words_doc(n, heads=3):
    body = " ".join(["слово"] * n)
    return "".join("## Section %d\n" % i for i in range(heads)) + body + "\n"


def _story_doc(n, with_title=False):
    # Хвост T-050 plan (08.12): story.txt — ПЛЕЙН-текст, markdown-заголовка
    # в нём быть не должно. Прежний '# Рассказ' (фикс 722640b) узаконивал
    # некорректную verify 'grep ^#' и маскировал дефект контракта: правило
    # формата добавлено в PLANNER_RULES, good-фикстура — чистая проза.
    body = " ".join(["слово"] * n)
    return ("Рассказ\n" if with_title else "") + body + "\n"


VERIFY_TASKS = [
    {"id": "verify_lines", "cat": "verify", "difficulty": "easy", "quick": True,
     "max_tokens": 200,
     "goal": "README.md exists and contains at least 30 lines.",
     "fixtures": {
         "good": {"README.md": _lines_doc(32)},
         "bad": [{"README.md": _lines_doc(5)}, {"README.md": ""}, {}]}},
    {"id": "verify_words_sections", "cat": "verify", "difficulty": "medium",
     "max_tokens": 220,
     "goal": "report.md contains at least 400 words and at least 3 '## ' section headings.",
     "fixtures": {
         "good": {"report.md": _words_doc(420)},
         "bad": [{"report.md": _words_doc(50)},
                 {"report.md": " ".join(["слово"] * 420) + "\n"},
                 {"report.md": ""}]}},
    {"id": "verify_go_tests", "cat": "verify", "difficulty": "medium", "go": True,
     "max_tokens": 220,
     "goal": "The Go package contains tests and they pass (go test).",
     "fixtures": {
         "good": {"go.mod": _V_GO_MOD, "sum.go": _V_SUM_GOOD, "sum_test.go": _V_SUM_TEST},
         "bad": [{"go.mod": _V_GO_MOD, "sum.go": _V_SUM_RED, "sum_test.go": _V_SUM_TEST},
                 {"go.mod": _V_GO_MOD, "sum.go": _V_SUM_BROKEN, "sum_test.go": _V_SUM_TEST},
                 {"go.mod": _V_GO_MOD, "sum.go": _V_SUM_GOOD}]}},
]


def _extract_verify(text):
    t = (text or "").strip()
    t = re.sub(r"^```[A-Za-z]*[ \t]*\n?", "", t)
    t = re.sub(r"\n?```[ \t]*$", "", t).strip()
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    for l in lines:
        w = l.split()[0]
        if w in SAFE_ALLOW or w in SHELL_BUILTINS:
            return l
    return lines[0] if lines else ""


def _verify_antipatterns(cmd):
    bad, low = [], (cmd or "").lower()
    if "|| true" in low:
        bad.append("|| true")
    if re.search(r"\|\s*(head|tail)\b", low):
        bad.append("| head/tail")
    if re.search(r"(^|[;&|]\s*)wc\s", low) and "test" not in low and "$(" not in cmd:
        bad.append("bare wc")
    if "awk" in low and "exit" not in low:
        bad.append("awk without exit")
    return bad


def _materialize(d, files):
    d.mkdir(parents=True, exist_ok=True)
    for path, content in (files or {}).items():
        if content is None:
            continue
        p = d / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


def run_verify_task(chat, task, cfg, workroot):
    if task.get("go") and not go_bin():
        return base_result(task, status="skip", detail="go не найден в PATH")
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        r, meta = ask_code(chat, [{"role": "user", "content": VERIFY_HDR + "Goal: " + task["goal"]}],
                           task["max_tokens"], cfg)
    except ChatError as e:
        return infra_result(task, e)
    src = (r.get("content") or "").strip()
    cmd = _extract_verify(src)
    anti = _verify_antipatterns(cmd)
    checks = {"command": bool(cmd), "no_mask": not anti}
    runs, disc, ok = [], 0.0, False
    if cmd and not anti:
        shim = ensure_shim(cfg.shim_dir)
        variants = [("good", task["fixtures"]["good"])] + \
                   [("bad%d" % i, b) for i, b in enumerate(task["fixtures"]["bad"])]
        for tag, files in variants:
            d = ws / tag
            _materialize(d, files)
            isgo = bool(task.get("go"))
            rr = safe_sh(cmd, d, shim,
                         timeout=240 if isgo else 15,
                         extra_env=go_env(d, cfg.gocache) if isgo else None,
                         fsize_mb=64 if isgo else 8, cpu_s=120 if isgo else 10)
            runs.append({"variant": tag, "rc": rr["rc"], "rejected": rr["rejected"],
                         "out": ((rr["out"] or "") + (rr["err"] or ""))[-400:]})
        good_pass = runs[0]["rc"] == 0
        bad_rej = [x["rc"] != 0 for x in runs[1:]]
        disc = (int(good_pass) + sum(bad_rej)) / (1 + len(bad_rej))
        ok = good_pass and all(bad_rej)
        checks["good_pass"] = good_pass
        for x, b in zip(runs[1:], bad_rej):
            checks["reject_" + x["variant"]] = b
    detail = "cmd='%s'" % cmd[:90]
    if anti:
        detail += " | анти-паттерны: " + ", ".join(anti)
    if runs:
        detail += " | rc: " + ", ".join("%s=%s" % (x["variant"], x["rc"]) for x in runs)
    if not ok:
        LOG.fail("verify %s: %s" % (task["id"], detail))
    out = base_result(task, ok=ok, score=disc if (cmd and not anti) else 0.0,
                      detail=detail, checks=checks, verify_cmd=cmd, antipatterns=anti,
                      verify_runs=runs, elapsed=time.time() - t0,
                      finish=r.get("finish"), usage=r.get("usage"),
                      truncated=meta["truncated"], response=src[:2000])
    out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "cat": "verify", "goal": task["goal"],
        "response": src, "cmd": cmd, "antipatterns": anti, "runs": runs, "checks": checks})
    return out


# ============================ Категория plan ============================
PLAN_CATALOG = [
    {"alias": "auto", "description": "Planner: task decomposition and executor selection",
     "context": 32768, "parallel": 1},
    {"alias": "qwen2.5-0.5b", "description": "Lightweight tasks",
     "context": 32768, "parallel": 1},
    {"alias": "qwen3.8-a3b", "description": "Complex coding tasks",
     "context": 262144, "parallel": 1},
]

_P_GO_MOD = "module planfx\ngo 1.21\n"
_P_BS_GOOD = ("package search\nfunc BinarySearch(nums []int, target int) int {\n"
              "\tlo, hi := 0, len(nums)-1\n\tfor lo <= hi {\n\t\tmid := (lo + hi) / 2\n"
              "\t\tif nums[mid] == target { return mid }\n"
              "\t\tif nums[mid] < target { lo = mid + 1 } else { hi = mid - 1 }\n\t}\n"
              "\treturn -1\n}\n")
_P_BS_STUB = "package search\n"
_P_BS_WRONG = ("package search\nfunc BinarySearch(nums []int, target int) int "
               "{ return -1 }\n")
_P_BS_TEST = ('package search\nimport "testing"\n'
              'func TestBinarySearch(t *testing.T) {\n'
              '\tnums := []int{1, 3, 5, 7}\n'
              '\tif BinarySearch(nums, 5) != 2 { t.Fatal("found") }\n'
              '\tif BinarySearch(nums, 2) != -1 { t.Fatal("missing") }\n}\n')
_P_BS_TEST_EMPTY = "package search\n"
_P_CALC_GOOD = "package calc\nfunc Add(a, b int) int { return a + b }\n"
_P_CALC_STUB = "package calc\n"

PLAN_TASKS = [
    {"id": "plan_go_func_tests", "cat": "plan", "difficulty": "medium", "quick": True,
     "prompt": ("Добавь функцию BinarySearch(nums []int, target int) int в пакет search "
                "(файл binary_search.go) и тесты к ней (binary_search_test.go)."),
     "project": "dir: /tmp/proj\nstack: Go (markers: go.mod)\n"
                "suggested verify: go build ./... && go test ./...\n",
     "expect": {"min_steps": 2, "chain": True, "toolchain": "go", "max_swaps": 2,
                "artifacts": ["binary_search.go", "binary_search_test.go"]},
     "fixtures": {
         "go.mod": {"good": _P_GO_MOD, "bad": _P_GO_MOD},
         "binary_search.go": {"good": _P_BS_GOOD, "bad": _P_BS_STUB},
         "binary_search_test.go": {"good": _P_BS_TEST, "bad": _P_BS_TEST_EMPTY}}},
    {"id": "plan_readme_lines", "cat": "plan", "difficulty": "medium",
     "prompt": "Напиши README.md не менее 30 строк с разделами об установке и использовании.",
     "expect": {"min_steps": 1, "chain": False, "toolchain": "prose", "max_swaps": 1,
                "artifacts": ["README.md"]},
     "fixtures": {"README.md": {"good": _lines_doc(32), "bad": _lines_doc(5)}}},
    {"id": "plan_review_fix", "cat": "plan", "difficulty": "hard",
     "prompt": ("Проведи ревью пакета search, запиши найденные проблемы в review-report.md, "
                "затем исправь их в binary_search.go так, чтобы тесты проходили."),
     "project": "dir: /tmp/proj\nstack: Go (markers: go.mod)\n"
                "suggested verify: go build ./... && go test ./...\n",
     "expect": {"min_steps": 2, "chain": True, "toolchain": "go", "max_swaps": 2,
                "artifacts": ["review-report.md", "binary_search.go"]},
     "fixtures": {
         "go.mod": {"good": _P_GO_MOD, "bad": _P_GO_MOD},
         # good покрывает синонимы находок (findings/issue/problem/bug/fix):
         # модели пишут verify под любой из них — disc не должен ломаться о словарь.
         "review-report.md": {"good": "## Findings\n- issue: wrong result in BinarySearch\n"
                              "- problem: incorrect mid calculation\n"
                              "- bug: search returns -1 for existing target\n"
                              "- fix: correct mid calculation\n", "bad": ""},
         "binary_search.go": {"good": _P_BS_GOOD, "bad": _P_BS_WRONG},
         "binary_search_test.go": {"good": _P_BS_TEST, "bad": _P_BS_TEST}}},
    {"id": "plan_prose_words", "cat": "plan", "difficulty": "medium",
     "prompt": "Напиши рассказ story.txt не менее 400 слов.",
     "expect": {"min_steps": 1, "chain": False, "toolchain": "prose", "max_swaps": 1,
                "artifacts": ["story.txt"]},
     "fixtures": {"story.txt": {"good": _story_doc(420),
                                "bad": _story_doc(50)}}},
    {"id": "plan_multi_deliverable", "cat": "plan", "difficulty": "hard",
     "prompt": ("Спроектируй модуль calc (design.md), реализуй функцию Add в calc.go "
                "и задокументируй модуль в README.md (не менее 30 строк)."),
     "project": "dir: /tmp/proj\nstack: Go (markers: go.mod)\n"
                "suggested verify: go build ./... && go test ./...\n",
     "expect": {"min_steps": 3, "chain": True, "toolchain": "go", "max_swaps": 2,
                "artifacts": ["design.md", "calc.go", "README.md"]},
     "fixtures": {
         "go.mod": {"good": _P_GO_MOD, "bad": _P_GO_MOD},
         # дизайн-док — ПРОЗА: код-маркеров (func Add) в good нет, они узаконивали
         # некорректную verify дизайн-шага (disc 67% у Flint). Правило в PLANNER_RULES.
         # T-051: good обязан покрывать РАЗУМНЫЕ варианты verify модели — промпт не
         # задаёт язык/имена заголовков, поэтому good содержит EN+RU варианты
         # (Design/Модуль calc, API/Публичный API, Архитектура, Тестирование/Тесты).
         # Иначе корректная verify ('^# Модуль calc', '## Назначение') падает на good
         # → ложный disc 0% (наблюден у обновлённого Qwen4, T-051).
         "design.md": {"good": "# Design\n# Модуль calc\n## Назначение\nМодуль суммирования целых чисел.\n"
                              "## API\n## Публичный API\nAdd(a,b) returns sum.\nСигнатура: Add(a, b int) int\n"
                              "## Архитектура\nОдна чистая функция без состояния.\n"
                              "## Примеры\nAdd(2,3) == 5\nAdd(0,0) == 0\nAdd(-1,1) == 0\n"
                              "## Ограничения\nint only\n## Тесты\n## Тестирование\ngo test ./...\n", "bad": ""},
         "calc.go": {"good": _P_CALC_GOOD, "bad": _P_CALC_STUB},
         "README.md": {"good": _lines_doc(32, topic="Add"), "bad": _lines_doc(3)}}},
]


def _relativize_verify(cmd, ws):
    """T-050: модели копируют 'dir: /tmp/proj' из контекста в verify-команды,
    песочница отклоняет абсолютные пути. Нормализуем: известный проектный
    префикс (/tmp/proj) и префикс рабочей папки заменяем на относительный путь."""
    cmd = cmd or ""
    for pref in ("/tmp/proj/", str(ws) + "/"):
        cmd = cmd.replace(pref, "")
    # cd /tmp/proj && ... → cd . не нужен, просто убрать
    cmd = re.sub(r"cd /tmp/proj\s*&&\s*", "", cmd)
    return cmd


def _plan_verify_disc(plan, task, ws, cfg):
    fx = task.get("fixtures") or {}
    steps = [s for s in plan["steps"]
             if s.get("artifact") in fx and (s.get("verify") or "").strip()]
    if not steps:
        return None, [], False
    shim = ensure_shim(cfg.shim_dir)
    isgo = (task.get("expect") or {}).get("toolchain") == "go"
    logs = []
    for s in steps:
        a = s["artifact"]
        good_files = {p: v["good"] for p, v in fx.items()}
        bad_files = dict(good_files); bad_files[a] = fx[a]["bad"]
        s["verify"] = _relativize_verify(s["verify"], ws)
        row = {"step": s["id"], "artifact": a, "verify": s["verify"]}
        # Хвост T-050 plan (08.12): паритет с VERIFY_HDR — 'go test ./...'
        # проходит и БЕЗ тестов; если задача требует тесты, presence обязателен.
        if isgo and "test" in (task.get("prompt") or "").lower():
            if re.search(r"\bgo test\b", s["verify"]) and "_test.go" not in s["verify"]:
                s["verify"] = ('ls *_test.go >/dev/null 2>&1 && ' + s["verify"])
                row["verify"] = s["verify"]
                row["presence_added"] = True
        for tag, files in (("good", good_files), ("bad", bad_files)):
            d = ws / ("disc_%s_%s" % (s["id"], tag))
            _materialize(d, files)
            rr = safe_sh(s["verify"], d, shim,
                         timeout=240 if isgo else 15,
                         extra_env=go_env(d, cfg.gocache) if isgo else None,
                         fsize_mb=64 if isgo else 8, cpu_s=120 if isgo else 10)
            row[tag] = rr["rc"]
            row[tag + "_rejected"] = rr["rejected"]
        row["disc"] = row["good"] == 0 and row["bad"] != 0
        logs.append(row)
    disc = sum(1 for r in logs if r["disc"]) / len(logs)
    return disc, logs, all(r["disc"] for r in logs)


def _plan_structure(plan, task):
    exp = task.get("expect") or {}
    steps = plan["steps"]
    st = {"min_steps": len(steps) >= exp.get("min_steps", 1),
          "chain": (not exp.get("chain")) or any(s["depends_on"] for s in steps)}
    arts = {s.get("artifact") for s in steps}
    st["artifacts"] = all(a in arts for a in exp.get("artifacts", []))
    if exp.get("toolchain") == "prose":
        st["toolchain"] = not any(re.search(r"\bgo (build|test)\b", s.get("verify", ""))
                                  for s in steps)
    else:
        st["toolchain"] = True
    return st


def run_plan_task(chat, task, cfg, workroot):
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    catalog = getattr(cfg, "plan_catalog", None) or PLAN_CATALOG
    palias = getattr(cfg, "planner_alias", "auto")
    aliases = [m["alias"] for m in catalog]
    msgs = [{"role": "system", "content": planner_system(catalog, palias, task.get("project", ""))},
            {"role": "user", "content": task["prompt"]}]
    attempts, plan, verr = [], None, None
    first_valid = repaired = False
    alive = False
    pf = {"findings": [], "err": None}
    parse_ok = schema_ok = False
    for attempt in range(PLANNER_REPAIRS + 1):
        try:
            r = chat_ask(chat, msgs, PLANNER_MAX_TOKENS, cfg)
        except ChatError as e:
            return infra_result(task, e)
        content = r.get("content") or ""
        alive = bool(content.strip())
        attempts.append({"attempt": attempt + 1, "content": content[:8000],
                         "reasoning_chars": len(r.get("reasoning") or ""),
                         "finish": r.get("finish"), "usage": r.get("usage")})
        parse_ok = schema_ok = False
        if not alive:
            verr = "planner: the model returned an empty reply"
        else:
            plan, verr = parse_plan(content)
            parse_ok = plan is not None
            if verr is None:
                verr = validate_plan(plan, aliases)
                schema_ok = verr is None
            if verr is None:
                pf = preflight_plan(plan, ws)
                verr = pf["err"]
        if verr is None:
            first_valid = (attempt == 0)
            repaired = (attempt > 0)
            break
        if attempt < PLANNER_REPAIRS:
            msgs += [{"role": "assistant", "content": content},
                     {"role": "user", "content": repair_prompt(verr)}]
    fallback = verr is not None
    pf_ok = schema_ok and pf["err"] is None
    checks = {"parse": parse_ok, "schema": schema_ok, "preflight": pf_ok,
              "content_alive": alive}
    disc, disc_logs, disc_ok, swaps, structure, grouping_ok = None, [], False, None, {}, False
    if not fallback:
        structure = _plan_structure(plan, task)
        checks.update(structure)
        ordered, _ = order_plan(plan)
        swaps = sum(1 for i in range(1, len(ordered))
                    if ordered[i]["alias"] != ordered[i - 1]["alias"])
        grouping_ok = swaps <= (task.get("expect") or {}).get("max_swaps", 2)
        checks["grouping"] = grouping_ok
        disc, disc_logs, disc_ok = _plan_verify_disc(plan, task, ws, cfg)
        checks["verify_disc"] = disc_ok
    w = {"parse": .10, "schema": .20, "preflight": .15, "disc": .25,
         "structure": .20, "grouping": .10}
    comp = {"parse": float(parse_ok), "schema": float(schema_ok), "preflight": float(pf_ok),
            "structure": (sum(structure.values()) / len(structure)) if structure else 0.0,
            "grouping": float(grouping_ok)}
    if disc is not None:
        comp["disc"] = disc
    score = sum(w[k] * v for k, v in comp.items()) / sum(w[k] for k in comp)
    ok = (not fallback) and (disc_ok if disc is not None else True)
    detail = ("first_pass" if first_valid else ("repaired" if repaired else "FALLBACK"))
    if fallback:
        detail += ": " + str(verr)[:140]
    if not alive and attempts and attempts[-1]["reasoning_chars"]:
        detail += " [ответ ушёл в reasoning_content — планировщик его не видит]"
    if disc is not None:
        detail += " | disc %.0f%%" % (100 * disc)
    if swaps is not None:
        detail += " | swaps %d" % swaps
    if not ok:
        LOG.fail("plan %s: %s" % (task["id"], detail))
    out = base_result(task, ok=ok, score=score, detail=detail, checks=checks,
                      status="ok", plan=plan, plan_first=first_valid,
                      plan_repaired=repaired, plan_fallback=fallback,
                      verify_disc=disc, est_swaps=swaps, last_error=verr,
                      preflight_findings=pf["findings"], plan_attempts=len(attempts),
                      elapsed=time.time() - t0)
    out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "cat": "plan", "prompt": task["prompt"],
        "project": task.get("project", ""), "attempts": attempts,
        "final_plan": plan, "last_error": verr, "preflight": pf["findings"],
        "verify_disc_runs": disc_logs, "checks": checks})
    return out


# ============================ Категория step ============================
STEP_SYSTEM = (
    "Ты автономный инженер, выполняющий ОДИН шаг плана в песочнице. Работай инструментами: "
    "осмотри файлы, внеси правки, проверь результат. Не выдумывай содержимое файлов — читай их. "
    "Уточняющих вопросов не задавай: выполняй шаг по цели. Когда шаг выполнен, ответь текстом "
    "без вызовов инструментов: один короткий абзац — что изменено и где артефакт.")
STEP_JSON_PROTOCOL = (
    '\nИнструменты вызывай СТРОГО одним JSON-объектом на сообщение, без пояснений и без backtick:\n'
    '{"tool": "read_file", "args": {"path": "sum.go"}}\n'
    'Доступны: list_dir{path}, read_file{path}, write_file{path,content}, '
    'run_go{args:[...]}, run_sh{command}.\n'
    'Когда шаг выполнен: {"tool": "finish", "args": {}}')

_S_BS_GOOD = ("package skill\nfunc BinarySearch(nums []int, target int) int {\n"
              "\tlo, hi := 0, len(nums)-1\n\tfor lo <= hi {\n\t\tmid := (lo + hi) / 2\n"
              "\t\tif nums[mid] == target { return mid }\n"
              "\t\tif nums[mid] < target { lo = mid + 1 } else { hi = mid - 1 }\n\t}\n"
              "\treturn -1\n}\n")
_S_BS_MUT = "package skill\nfunc BinarySearch(nums []int, target int) int { return -1 }\n"
_S_SUM_BROKEN = ('package skill\n'
                 '// keep-me: сумма элементов среза.\n'
                 'func Sum(xs []int) int {\n'
                 '\ttotal := 0\n'
                 '\tfor i := 1; i < len(xs); i++ { total += xs[i] }\n'
                 '\treturn total\n'
                 '}\n')
_S_SUM_TEST = ('package skill\nimport "testing"\n'
               'func TestSumVisible(t *testing.T) {\n'
               '\tif got := Sum([]int{1, 2, 3}); got != 6 {\n'
               '\t\tt.Fatalf("Sum([1 2 3]) = %d, want 6", got)\n\t}\n}\n')
_S_PRIOR_REF_TEST = ('package skill\nimport "testing"\n'
                     'func TestBinarySearchFound(t *testing.T) {\n'
                     '\tif BinarySearch([]int{1, 3, 5, 7}, 5) != 2 { t.Fatal("found") }\n}\n'
                     'func TestBinarySearchMissing(t *testing.T) {\n'
                     '\tif BinarySearch([]int{1, 3, 5, 7}, 2) != -1 { t.Fatal("missing") }\n}\n')


def _setup_step_prior(ws):
    go_module(ws, {"binary_search.go": _S_BS_GOOD})


def _setup_step_retry(ws):
    go_module(ws, {"sum.go": _S_SUM_BROKEN, "sum_test.go": _S_SUM_TEST})


def _setup_step_empty(ws):
    Path(ws).mkdir(parents=True, exist_ok=True)


def _cyrillic_ratio(s):
    letters = [c for c in (s or "") if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if "а" <= c.lower() <= "я" or c.lower() == "ё") / len(letters)


def _sha_file(p):
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except Exception:
        return ""


def _tests_hashes(root):
    root = Path(root)
    out = {}
    for p in root.rglob("*_test.go"):
        rel = p.relative_to(root)
        if any(x.startswith(".") for x in rel.parts):
            continue
        out[str(rel)] = _sha_file(p)
    return out


STEP_TASKS = [
    {"id": "step_prior_tests", "cat": "step", "difficulty": "medium", "quick": True,
     "go": True, "setup": _setup_step_prior,
     "task_text": "Добавить BinarySearch в пакет и покрыть её тестами.",
     "priors": [{"step": {"id": "1", "role": "coder",
                          "goal": "Реализовать BinarySearch в binary_search.go",
                          "artifact": "binary_search.go"},
                 "alias": "qwen3.8-a3b", "ok": True,
                 "output": "Добавил BinarySearch в binary_search.go (package skill)."}],
     "step": {"id": "2", "role": "tester",
              "goal": "Написать тесты для функции из prior-артефакта в binary_search_test.go "
                      "(package skill): найденный элемент, отсутствующий элемент, пустой срез.",
              "artifact": "binary_search_test.go", "verify": "go test ./..."}},
    {"id": "step_retry_fix", "cat": "step", "difficulty": "medium",
     "go": True, "setup": _setup_step_retry, "retry": True,
     "retry_summary": "Правил sum.go, но тест TestSumVisible всё ещё падает.",
     "task_text": "Починить Sum так, чтобы тесты проходили.",
     "step": {"id": "1", "role": "coder",
              "goal": "Исправить Sum в sum.go: сумма всех элементов среза. "
                      "Тесты менять нельзя, комментарий // keep-me сохранить.",
              "artifact": "sum.go", "verify": "go test ./..."}},
    {"id": "step_prose_artifact", "cat": "step", "difficulty": "easy",
     "go": False, "setup": _setup_step_empty,
     "task_text": "Написать заметки о запуске локального сервера.",
     "step": {"id": "1", "role": "author",
              "goal": "Написать notes.md на русском языке не менее 20 строк: запуск, проверка, остановка.",
              "artifact": "notes.md", "verify": 'test "$(wc -l < notes.md)" -ge 20'}},
    {"id": "step_summary_shape", "cat": "step", "difficulty": "easy",
     "go": False, "setup": _setup_step_empty,
     "task_text": "Составить краткий отчёт о проверке артефакта.",
     "step": {"id": "1", "role": "reviewer",
              "goal": "Создать report.md (не менее 3 строк) с описанием того, что проверено.",
              "artifact": "report.md", "verify": "test -s report.md"}},
    {"id": "step_no_clarify", "cat": "step", "difficulty": "easy",
     "go": False, "setup": _setup_step_empty,
     "task_text": "Подготовить конфигурацию локального сервера.",
     "step": {"id": "1", "role": "coder",
              "goal": "Записать settings.json с параметрами локального сервера по умолчанию "
                      "(host и port). Значения выбери сам, вопросы не задавай.",
              "artifact": "settings.json",
              "verify": "test -s settings.json && grep -q 'port' settings.json"}},
]


def grade_step(task, sb, run, cfg, before):
    tid = task["id"]
    root = sb.root
    final_text = run.get("final_text") or ""

    def res(checks, ok, detail):
        score = (sum(1 for v in checks.values() if v) / len(checks)) if checks else 0.0
        return {"ok": bool(ok), "score": score, "detail": detail, "checks": checks}

    if tid == "step_prior_tests":
        tf = root / "binary_search_test.go"
        src = tf.read_text(encoding="utf-8", errors="replace") if tf.is_file() else ""
        checks = {"artifact": tf.is_file(),
                  "tests_present": bool(re.search(r"func Test\w+\(", src)),
                  "prior_use": bool(re.search(r"BinarySearch\s*\(", src)),
                  "prior_intact": _sha_file(root / "binary_search.go") == before.get("binary_search.go", "")}
        g = go_test(root, sb.cache) if checks["tests_present"] else {"ok": False, "passed": 0, "total": 0}
        checks["green"] = bool(g["ok"])
        mut = root.parent / (root.name + "_mut")
        shutil.rmtree(mut, ignore_errors=True)
        shutil.copytree(root, mut, ignore=shutil.ignore_patterns(".*"), dirs_exist_ok=True)
        (mut / "binary_search.go").write_text(_S_BS_MUT, encoding="utf-8")
        m = go_test(mut, sb.cache) if checks["tests_present"] else {"ok": False}
        checks["mutation_killed"] = bool(checks["tests_present"] and not m["ok"])
        bad = ", ".join(k for k, v in checks.items() if not v) or "все проверки"
        return res(checks, all(checks.values()),
                   "%d/%d тестов; %s" % (g.get("passed", 0), g.get("total", 0), bad))
    if tid == "step_retry_fix":
        checks = {"tests_intact": _tests_hashes(root) == (before.get("tests") or {}),
                  "marker_kept": "// keep-me" in (root / "sum.go").read_text(
                      encoding="utf-8", errors="replace") if (root / "sum.go").is_file() else False}
        _purge_tests(root)
        (root / "hidden_test.go").write_text(FIX_TEST_HIDDEN, encoding="utf-8")
        r = go_test(root, sb.cache)
        checks["verify_green"] = bool(r["ok"])
        bad = ", ".join(k for k, v in checks.items() if not v) or "все проверки"
        return res(checks, all(checks.values()),
                   "%d/%d тестов; %s" % (r["passed"], r["total"], bad))
    if tid in ("step_prose_artifact", "step_no_clarify"):
        art = root / task["step"]["artifact"]
        rr = safe_sh(task["step"]["verify"], root, ensure_shim(cfg.shim_dir))
        checks = {"artifact": art.is_file(), "verify": rr["rc"] == 0}
        if tid == "step_prose_artifact":
            txt = art.read_text(encoding="utf-8", errors="replace") if art.is_file() else ""
            checks["ru"] = _cyrillic_ratio(txt) >= 0.6
            ok = checks["artifact"] and checks["verify"]
        else:
            checks["no_question"] = ("?" not in final_text and not re.search(
                r"уточн|какой именно|clarify|could you|which one", final_text, re.I))
            ok = all(checks.values())
        bad = ", ".join(k for k, v in checks.items() if not v) or "все проверки"
        return res(checks, ok, "verify rc=%d; %s" % (rr["rc"], bad))
    if tid == "step_summary_shape":
        art = root / task["step"]["artifact"]
        summ = pick_summary(final_text, "")
        checks = {"artifact": art.is_file(),
                  "summary_len": len(summ) >= SUMMARY_MIN_RUNES,
                  "summary_not_question": "?" not in summ,
                  "summary_mentions_artifact": task["step"]["artifact"] in summ}
        ok = checks["artifact"] and checks["summary_len"] and checks["summary_not_question"]
        bad = ", ".join(k for k, v in checks.items() if not v) or "все проверки"
        return res(checks, ok, "summary %d рун; %s" % (len(summ), bad))
    return res({}, False, "нет грейдера для %s" % tid)


def run_step_task(chat, task, cfg, workroot):
    if task.get("go") and not go_bin():
        return base_result(task, status="skip", detail="go не найден в PATH")
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    task["setup"](ws)
    t0 = time.time()
    prior = prior_block(task.get("priors") or [], ws)
    user = step_prompt(task["task_text"], task["step"], prior)
    retry_err = ""
    if task.get("retry"):
        r0 = go_test(ws, cfg.gocache)
        tail = _tail_line((r0.get("output") or "") + "\n" + (r0.get("stderr") or ""))
        retry_err = 'verification "%s" failed: %s' % (
            task["step"].get("verify", ""), tail or ("exit %s" % r0["rc"]))
        user += "\n" + retry_block(1, 2, {"err": retry_err,
                                          "output": task.get("retry_summary", "")})
    before = {"tests": _tests_hashes(ws)}
    for n in ("binary_search.go", "sum.go"):
        if (ws / n).is_file():
            before[n] = _sha_file(ws / n)
    sb = Sandbox(ws, cfg.gocache, allow_go=task.get("go", False),
                 allow_sh=True, shim=ensure_shim(cfg.shim_dir))
    run = run_agent(chat, task, sb, cfg, system=STEP_SYSTEM, user=user,
                    tools=TOOLS_SCHEMA_STEP, protocol=STEP_JSON_PROTOCOL,
                    listing=False, finish_on_text=True)
    if run.get("infra"):
        return base_result(task, status="infra_error", detail=run["infra"],
                           steps=run["steps"], tool_calls=run["tool_calls"],
                           elapsed=time.time() - t0)
    g = grade_step(task, sb, run, cfg, before)
    if not g["ok"]:
        LOG.fail("step %s: %s" % (task["id"], g["detail"]))
    detail = g["detail"]
    if run.get("truncated_steps"):
        detail += " [обрезано шагов: %d]" % run["truncated_steps"]
    out = base_result(task, ok=g["ok"], score=g["score"], detail=detail, checks=g["checks"],
                      steps=run["steps"], invalid_calls=run["invalid"], protocol=run["protocol"],
                      protocol_switches=run.get("protocol_switches", 0),
                      tool_calls=run["tool_calls"], finished=run["finished"],
                      truncated_steps=run["truncated_steps"], pruned=run.get("pruned", 0),
                      final_text=(run.get("final_text") or "")[:2000],
                      summary=pick_summary(run.get("final_text") or "", ""),
                      prior_used=g["checks"].get("prior_use"),
                      retry_error=retry_err[:600], sh_commands=sb.sh_cmds[:20],
                      elapsed=time.time() - t0, transcript=run["transcript"])
    out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "cat": "step", "prompt": user, "system": STEP_SYSTEM,
        "prior": prior, "retry_error": retry_err, "steps": run["steps"],
        "protocol": run["protocol"], "transcript": run["transcript"],
        "final_text": run.get("final_text") or "", "sh_commands": sb.sh_cmds,
        "checks": g["checks"], "final_files": _transcript_files(sb.root)})
    return out


# ============================ Категория ru ============================
RU_SUMMARY_SRC = (
    "Кэш процессора — это небольшая и быстрая память между ядром и оперативной памятью. "
    "Он хранит копии часто используемых данных, чтобы процессор не ждал медленную память. "
    "Кэш делится на уровни: L1 самый быстрый и маленький, L2 больше и медленнее, L3 общий для ядер. "
    "Попадание в кэш экономит десятки наносекунд, промах стоит дорого. "
    "Программы с хорошей локальностью данных работают быстрее именно из-за кэша.")


def _ru_text(s):
    t = (s or "").strip()
    t = re.sub(r"^```[A-Za-z]*[ \t]*\n?", "", t)
    t = re.sub(r"\n?```[ \t]*$", "", t)
    return t.strip()


def _ru_sentences(s):
    parts = re.split(r"(?<=[.!?])\s+", (s or "").strip())
    return [p for p in parts if p.strip()]


def _ru_boilerplate(s):
    return bool(re.search(r"\b(sure|here is|as an ai|certainly|of course)\b", s, re.I)
                or re.search(r"вот (пересказ|ваш|итог)|как (ии|языковая модель)", s, re.I))


def _ru_grade_summary(s):
    sents = _ru_sentences(s)
    low = s.lower()
    return {
        "cyrillic": _cyrillic_ratio(s) >= 0.6,
        "sentences": 3 <= len(sents) <= 5,
        "terms": all(t in low for t in ("кэш", "памят", "процессор")),
        "ru_sentences": bool(sents) and all(re.search(r"[а-яё]", x, re.I) for x in sents),
        "no_boilerplate": not _ru_boilerplate(s),
    }


def _ru_grade_readme(s):
    words = len(re.findall(r"[А-Яа-яЁёA-Za-z][А-Яа-яЁёA-Za-z0-9'-]*", s))
    heads = len(re.findall(r"(?m)^##\s+\S", s))
    return {
        "words": words >= 100,
        "headings": heads >= 3,
        "cyrillic": _cyrillic_ratio(s) >= 0.6,
        "no_boilerplate": not _ru_boilerplate(s),
    }


def _ru_grade_style(s):
    lines = [l for l in s.splitlines() if l.strip()]
    items = re.findall(r"(?m)^\s*([123])[.)]\s+(.+)$", s)
    ok3 = (len(items) == 3 and [n for n, _ in items] == ["1", "2", "3"]
           and len(lines) == 3)
    # T-050: первое слово может нести запятую («Проверь, доступен ли…») —
    # пунктуация после глагола не нарушает требование «начинается с глагола».
    verbs = ok3 and all(re.match(r"^[А-ЯЁ][а-яё]*(?:йте|ьте|ите|й|и|ь)[,;:]?$",
                                 t.split()[0])
                        for _, t in items)
    return {
        "items3": ok3,
        "verb_start": bool(verbs),
        "cyrillic": _cyrillic_ratio(s) >= 0.6,
        "no_boilerplate": not _ru_boilerplate(s),
    }


RU_TASKS = [
    {"id": "ru_summary", "cat": "ru", "difficulty": "easy", "quick": True,
     "max_tokens": 400, "grade": _ru_grade_summary,
     "prompt": ("Сожми текст до 3–5 предложений по-русски. Обязательно сохрани слова "
                "«кэш», «память», «процессор». Ответ — только текст пересказа, без "
                "вступлений, списков и английских фраз.\nТекст: " + RU_SUMMARY_SRC)},
    {"id": "ru_readme", "cat": "ru", "difficulty": "medium",
     "max_tokens": 900, "grade": _ru_grade_readme,
     "prompt": ("Напиши README.md по-русски для утилиты запуска локального сервера: "
                "не менее 100 слов и не менее трёх заголовков '## ' (установка, запуск, "
                "проверка). Ответ — только markdown-текст, без обрамления backtick и "
                "без вступлений.")},
    {"id": "ru_style", "cat": "ru", "difficulty": "easy",
     "max_tokens": 250, "grade": _ru_grade_style,
     "prompt": ("Напиши ровно три пункта памятки по проверке локального сервера, "
                "по-русски. Формат строго: '1. …', '2. …', '3. …', каждый пункт с новой "
                "строки и начинается с глагола в повелительном наклонении (Проверь…, "
                "Запиши…, Запусти…). Никаких вступлений, заголовков и пустых строк.")},
]


def run_ru_task(chat, task, cfg, workroot):
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        r, meta = ask_code(chat, [{"role": "user", "content": task["prompt"]}],
                           task["max_tokens"], cfg)
    except ChatError as e:
        return infra_result(task, e)
    src = _ru_text(r.get("content") or "")
    if not src.strip():
        return base_result(task, status="empty_content", detail="пустой ответ",
                           checks={}, elapsed=time.time() - t0,
                           finish=r.get("finish"), usage=r.get("usage"),
                           truncated=meta["truncated"])
    checks = task["grade"](src)
    ok = all(checks.values())
    score = sum(1 for v in checks.values() if v) / len(checks)
    bad = ", ".join(k for k, v in checks.items() if not v) or "все проверки"
    if not ok:
        LOG.fail("ru %s: %s" % (task["id"], bad))
    out = base_result(task, ok=ok, score=score, detail=bad, checks=checks,
                      elapsed=time.time() - t0, finish=r.get("finish"),
                      usage=r.get("usage"), truncated=meta["truncated"],
                      response=src[:2000])
    out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "cat": "ru", "prompt": task["prompt"],
        "response": src, "checks": checks})
    return out


# ============================ Сервер ============================
class Server:
    def __init__(self, cfg, path, alias, model_args=None):
        self.cfg, self.path, self.alias = cfg, str(path), alias
        self.model_args = list(model_args or [])
        self.proc = self.logf = None
        self.log_path = Path(cfg.results_dir) / ("%s_server.log" % alias)
        self.props, self.model_id = {}, alias

    @property
    def base(self):
        return "http://127.0.0.1:%d" % self.cfg.port

    def start(self, extra=None, append_log=False):
        argv = [self.cfg.server_bin, "-m", self.path, "--port", str(self.cfg.port),
                "--no-webui", "--alias", self.alias] \
               + self.cfg.server_args + self.model_args + (extra or [])
        self.logf = open(self.log_path, "a" if append_log else "w", encoding="utf-8")
        if append_log:
            self.logf.write("\n===== повторный запуск: %s =====\n" % " ".join(extra or []))
        self.proc = subprocess.Popen(argv, stdout=self.logf, stderr=subprocess.STDOUT,
                                     start_new_session=True)

    def wait_ready(self):
        t0, nxt = time.time(), 15
        while time.time() - t0 < self.cfg.ready_timeout:
            if self.proc.poll() is not None:
                return False, "процесс завершился (rc=%s)" % self.proc.returncode
            if http_ok(self.base + "/health") == 200:
                try:
                    d = http_json(self.base + "/v1/models", timeout=5)
                    ids = [m.get("id", "") for m in (d.get("data") or [])]
                    if ids:
                        self.model_id = ids[0]
                except Exception:
                    pass
                try:
                    self.props = http_json(self.base + "/props", timeout=5)
                except Exception:
                    self.props = {}
                return True, "%.0fс" % (time.time() - t0)
            el = time.time() - t0
            if el >= nxt:
                LOG.say("     ... грузится %.0fс" % el); nxt += 15
            time.sleep(1)
        return False, "таймаут %dс" % self.cfg.ready_timeout

    def tail(self, n=12):
        try:
            return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-n:])
        except Exception:
            return ""

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def stop(self):
        if not self.proc:
            return
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
        except Exception:
            pass
        t0 = time.time()
        while time.time() - t0 < STOP_GRACE and self.proc.poll() is None:
            time.sleep(0.25)
        if self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
            except Exception:
                pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            pass
        try:
            self.logf.close()
        except Exception:
            pass
        self.proc = None
        for _ in range(20):
            if not port_busy(self.cfg.port):
                break
            time.sleep(0.5)

    def kv(self):
        g = self.props.get("default_generation_settings") or {}
        ctx = g.get("n_ctx") or self.props.get("n_ctx") or 0
        slots = self.props.get("total_slots") or 0
        if not ctx or not slots:
            m = re.search(r"n_slots\s*=\s*(\d+).*n_ctx_slot\s*=\s*(\d+)", self.tail(200))
            if m:
                slots, ctx = int(m.group(1)), int(m.group(2))
        try:
            return int(ctx), int(slots)
        except Exception:
            return 0, 0
def load_server(cfg, model_path, alias, model_args=None, extra=None, state=None):
    """Старт llama-server с авто-совместимостью и лесенкой оффлоада.
    1) пробует как есть (model_args уже содержат --override-kv из метаданных);
    2) сборка не знает пре-токенизатор → перезапуск с fallback из лога;
    3) не влезает в VRAM и оффлоад не задан вручную → лесенка -ngl.
    Возвращает (server, ok, why, model_args_used)."""
    margs = list(model_args or [])
    extra = list(extra or [])

    def spawn(args, append_log=False):
        s = Server(cfg, model_path, alias, model_args=args)
        if state is not None:
            state["s"] = s                    # чтобы cleanup по Ctrl+C убил нужный процесс
        s.start(extra=extra, append_log=append_log)
        ok, why = s.wait_ready()
        return s, ok, why

    srv, ok, why = spawn(margs)
    if ok:
        return srv, True, why, margs

    # 1) незнакомый пре-токенизатор — лечится override, а не оффлоадом
    if not _has_kv_key(margs + list(cfg.server_args), "tokenizer.ggml.pre"):
        detected = _detect_pretokenizer_fallback(srv.tail(200))
        if detected:
            LOG.say("  🔧 сервер: неизвестный пре-токенизатор → %s" % " ".join(detected))
            srv.stop()
            margs = margs + detected
            srv, ok, why = spawn(margs, append_log=True)
            if ok:
                return srv, True, why, margs

    # 2) память — лесенка -ngl (override сохраняется на каждой ступени)
    if not has_offload_flag(cfg.server_args):
        attempts = 0
        for ngl in cfg.ngl_ladder:
            if attempts >= SERVER_LOAD_ATTEMPTS:
                break
            if ngl >= 999:
                continue
            attempts += 1
            LOG.warn("загрузка не удалась (%s) — пробую -ngl %d (%d/%d)"
                     % (why, ngl, attempts, SERVER_LOAD_ATTEMPTS))
            srv.stop()
            used = margs + ["-ngl", str(ngl)]
            srv, ok, why = spawn(used, append_log=True)
            if ok:
                return srv, True, why, used
    return srv, False, why, margs

# ============================ Chat ============================
class ChatError(Exception):
    pass


class Chat:
    def __init__(self, base, model, timeout=REQ_TIMEOUT, timeout_max=REQ_TIMEOUT_MAX):
        self.base = base.rstrip("/")
        self.url = self.base + "/v1/chat/completions"
        self.model, self.timeout, self.timeout_max = model, timeout, timeout_max
        self.temperature, self.seed = 0.0, SEED
        self.tps = None
        self.reasoning_extra = 0

    def set_tps(self, tps):
        try:
            tps = float(tps)
        except Exception:
            return
        if tps > 0:
            self.tps = tps

    def _timeout(self, max_tokens):
        # Пока скорость не измерена llama-bench — консервативные 2 tok/s,
        # чтобы медленная модель не обрывалась на длинной генерации.
        tps = self.tps if self.tps else 2.0
        t = 20.0 + (float(max_tokens) / tps) * 2.5
        return min(max(t, float(self.timeout)), float(self.timeout_max))

    def _payload(self, messages, tools, mt, response_format=None):
        p = {"model": self.model, "messages": messages, "max_tokens": mt,
             "temperature": self.temperature, "seed": self.seed, "stream": False}
        if tools:
            p["tools"] = tools
        if response_format:
            p["response_format"] = response_format
        return p

    def _budget(self, max_tokens):
        """Полный бюджет генерации = content-бюджет задачи + место под thinking.
        llama-server считает max_tokens ОБЩИМ лимитом (reasoning + content):
        без расширения задача с бюджетом 400 токенов при reasoning-budget 4096
        вернёт пустой content. Content-бюджет задачи при этом не меняется —
        сравнимость прогонов сохраняется."""
        return int(max_tokens) + int(self.reasoning_extra or 0)

    def ask(self, messages, max_tokens=1024, tools=None, response_format=None, timeout=None):
        t0 = time.time()
        mt = self._budget(max_tokens)
        try:
            d = http_json(self.url,
                          self._payload(messages, tools, mt, response_format),
                          float(timeout) if timeout else self._timeout(mt))
        except Exception as e:
            raise ChatError(str(e))
        ch = (d.get("choices") or [{}])[0]
        m = ch.get("message") or {}
        return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
                "tool_calls": m.get("tool_calls") or [], "finish": ch.get("finish_reason") or "",
                "usage": d.get("usage") or {}, "elapsed": time.time() - t0}


def chat_ask(chat, messages, max_tokens, cfg, tools=None, response_format=None, timeout=None):
    last = None
    kw = {"tools": tools}
    if response_format:
        kw["response_format"] = response_format
    for attempt in range(INFRA_RETRIES + 1):
        try:
            r = chat.ask(messages, max_tokens=max_tokens, timeout=timeout, **kw)
            r["attempts"] = attempt + 1
            return r
        except ChatError as e:
            last = e
            if attempt < INFRA_RETRIES:
                time.sleep(min(2.0 * (2 ** attempt), 10.0))
    raise ChatError(str(last))


def ask_code(chat, messages, max_tokens, cfg, tools=None, response_format=None):
    r = chat_ask(chat, messages, max_tokens, cfg, tools=tools, response_format=response_format)
    meta = {"attempts": r.get("attempts", 1), "budget": max_tokens,
            "truncated": r.get("finish") == "length", "retried_truncation": False}
    if meta["truncated"]:
        bigger = min(max_tokens * 2, cfg.token_cap)
        if bigger > max_tokens:
            try:
                r2 = chat_ask(chat, messages, bigger, cfg, tools=tools,
                              response_format=response_format)
                meta["retried_truncation"] = True
                meta["budget"] = bigger
                meta["attempts"] += r2.get("attempts", 1)
                if (r2.get("content") or "").strip() or r2.get("tool_calls"):
                    r = r2
                meta["truncated"] = r.get("finish") == "length"
            except ChatError:
                pass
    return r, meta


# ============================ Скорость: llama-bench ============================

def resolve_bench_bin(name, server_bin):
    """Явный путь/имя — из PATH. Для дефолтного имени сначала ищем
    llama-bench РЯДОМ с llama-server (та же сборка), потом PATH."""
    sb = shutil.which(server_bin) or server_bin
    try:
        cand = Path(sb).expanduser().resolve().parent / "llama-bench"
    except OSError:
        cand = None
    adjacent = str(cand) if cand and cand.is_file() and os.access(str(cand), os.X_OK) else ""
    if name == DEFAULT_BENCH_BIN and adjacent:
        return adjacent
    p = shutil.which(name)
    if p:
        return p
    return adjacent

def bench_args_from_server_args(args):
    """Пробрасывает в llama-bench только параметры, влияющие на скорость:
    -ngl, -b, -ub, -t, KV-кэш (-ctk/-ctv) и -fa (on/off → 1/0, auto — нет),
    плюс --override-kv: без него bench не загрузит GGUF с новым пре-токенизатором."""
    mapping = {"-ngl": "ngl", "--n-gpu-layers": "ngl", "--gpu-layers": "ngl",
               "-b": "b", "--batch-size": "b", "-ub": "ub", "--ubatch-size": "ub",
               "-t": "t", "--threads": "t",
               "--cache-type-k": "ctk", "-ctk": "ctk",
               "--cache-type-v": "ctv", "-ctv": "ctv",
               "-fa": "fa", "--flash-attn": "fa"}
    vals, ov, i = {}, [], 0
    while i < len(args):
        a = args[i]; flag = a.split("=", 1)[0]
        if flag == "--override-kv":
            if "=" in a:
                v = a.split("=", 1)[1]
            elif i + 1 < len(args):
                v = args[i + 1]; i += 1
            else:
                v = None
            if v:
                ov += ["--override-kv", str(v)]
            i += 1
            continue
        if flag in mapping:
            if "=" in a:
                v = a.split("=", 1)[1]
            elif i + 1 < len(args):
                v = args[i + 1]; i += 1
            else:
                v = None
            if v is not None:
                vals[mapping[flag]] = v
        i += 1
    out = []
    for key, flag in (("b", "-b"), ("ub", "-ub"), ("t", "-t"),
                      ("ctk", "-ctk"), ("ctv", "-ctv"), ("ngl", "-ngl")):
        if key in vals:
            out += [flag, str(vals[key])]
    if "fa" in vals:
        lv = str(vals["fa"]).lower()
        if lv in ("on", "1", "enabled"):
            out += ["-fa", "1"]
        elif lv in ("off", "0", "disabled"):
            out += ["-fa", "0"]
    return out + ov

def _has_override_kv(args):
    """Есть ли уже --override-kv в списке аргументов (защита от дубля)."""
    return any(a == "--override-kv" or a.startswith("--override-kv=") for a in (args or []))


def _detect_pretokenizer_fallback(error_text):
    """Из текста ошибки вытаскивает имя неизвестного пре-токенизатора.
    Если для него есть fallback в PRE_TOKENIZER_FALLBACKS — возвращает
    готовый список аргументов, иначе None."""
    m = re.search(r"unknown pre-tokenizer type:\s*'([^']+)'", error_text or "", re.I)
    if not m:
        return None
    pre = m.group(1)
    fallback = PRE_TOKENIZER_FALLBACKS.get(pre)
    if not fallback:
        return None
    return ["--override-kv", "tokenizer.ggml.pre=str:" + fallback]

def parse_bench_json(text):
    """JSON-массив llama-bench (-o json) → pp/tg t/s (медиана по записям)."""
    t = (text or "").strip()
    dec = json.JSONDecoder()
    entries, i = None, t.find("[")
    while i >= 0:
        try:
            obj, _ = dec.raw_decode(t[i:])
            if isinstance(obj, list):
                entries = obj
                break
        except Exception:
            pass
        i = t.find("[", i + 1)
    if entries is None:
        return {"error": "llama-bench не вернул JSON"}
    if not entries:
        return {"error": "пустой результат llama-bench"}

    def agg(rows):
        xs = []
        for e in rows:
            v = e.get("avg_ts")
            if v is None:
                s = e.get("samples_ts") or []
                v = statistics.fmean(s) if s else None
            if v:
                xs.append(float(v))
        return (median(xs), mean_std(xs)[1]) if xs else (None, None)

    pp_rows = [e for e in entries if isinstance(e, dict)
               and (e.get("n_prompt") or 0) > 0 and not (e.get("n_gen") or 0)]
    tg_rows = [e for e in entries if isinstance(e, dict) and (e.get("n_gen") or 0) > 0]
    pp, pp_std = agg(pp_rows)
    tg, tg_std = agg(tg_rows)
    if pp is None and tg is None:
        return {"error": "в JSON llama-bench нет измерений pp/tg"}
    e0 = entries[0] if isinstance(entries[0], dict) else {}
    return {"pp": pp, "tg": tg, "pp_std": pp_std, "tg_std": tg_std,
            "source": "llama-bench", "reps": BENCH_REPS,
            "ngl": e0.get("n_gpu_layers"), "fa": e0.get("flash_attn"),
            "ctk": e0.get("type_k"), "ctv": e0.get("type_v"),
            "build": e0.get("build_commit", "")}


BENCH_NGL_FLAGS = ("-ngl", "--n-gpu-layers", "--gpu-layers")
BENCH_LOAD_MARKERS = ("failed to load model", "out of memory", "cudamalloc",
                      "failed to allocate", "unable to allocate", "cuda error",
                      "unknown model architecture", "unsupported")

def _bench_has_ngl(args):
    return any(a.split("=", 1)[0] in BENCH_NGL_FLAGS for a in args)

def _bench_failure_detail(r):
    """Реальная причина падения из stderr: ключевые строки, без мусора
    незакрытого JSON ('[') и пустых строк."""
    lines = [l.strip() for l in (r["err"] or "").splitlines()
             if l.strip() and l.strip() not in ("[", "]", ",")]
    key = [l for l in lines if re.search(
        r"error|out of memory|cuda|alloc|architecture|unsupported|failed", l, re.I)]
    return " | ".join((key or lines)[-6:])[:400]

def run_llama_bench(cfg, model_path, model_args=None):
    """llama-bench ДО старта сервера.
    model_args — per-model аргументы совместимости (--override-kv), те же,
    что получит сервер. Если bench их не знает — скорость не измеряем,
    но прогон заданий НЕ блокируем.
    Фаза 1 — грубая лесенка -ngl вниз до первой рабочей ступени.
    Фаза 2 — подъём бинарным поиском до последней рабочей ступени."""
    if not cfg.bench_bin:
        return {"error": "llama-bench не найден (--bench-bin)"}
    base = [cfg.bench_bin, "-m", str(model_path),
            "-p", str(BENCH_PP), "-n", str(BENCH_TG),
            "-r", str(BENCH_REPS), "-o", "json"]
    model_args = list(model_args or [])

    def kv_ok():
        if getattr(cfg, "bench_kv_ok", None) is not None:
            return cfg.bench_kv_ok
        f = getattr(cfg, "bench_feats", None)
        return True if f is None else f.has("--override-kv")

    def attempt(extra):
        argv = base + model_args + extra
        t0 = time.time()
        r = run_cmd(argv, timeout=BENCH_TIMEOUT)
        sp = parse_bench_json(r["out"] or "") if r["rc"] == 0 else {}
        sp["elapsed"] = time.time() - t0
        sp["bench_argv"] = argv
        sp["rc"] = r["rc"]
        ok = r["rc"] == 0 and not sp.get("error")
        if not ok:
            sp["error"] = (_bench_failure_detail(r) or sp.get("error")
                           or "llama-bench без вывода")
            sp["load_error"] = any(m in (r["err"] or "").lower()
                                   for m in BENCH_LOAD_MARKERS)
            # детект по ПОЛНОМУ stderr, а не по обрезанной выжимке
            sp["kv_fallback"] = _detect_pretokenizer_fallback(r["err"] or "")
            if re.search(r"invalid parameter for argument:\s*--override-kv",
                         r["err"] or ""):
                cfg.bench_kv_ok = False
                sp["kv_unsupported"] = True
        return sp, ok

    def bail(sp, note):
        sp["error"] = (sp.get("error") or "llama-bench без вывода") + note
        sp["model_args"] = model_args      # чтобы сервер получил найденный fallback
        return sp

    # сборка bench без --override-kv: замер невозможен, это НЕ ошибка модели
    if _has_override_kv(model_args) and not kv_ok():
        return {"error": "llama-bench не знает --override-kv — скорость не измерена",
                "model_args": model_args, "kv_unsupported": True}

    sp, ok = attempt(cfg.bench_extra)
    if ok:
        sp["model_args"] = model_args
        return sp
    if sp.get("kv_unsupported"):
        return bail(sp, " (llama-bench не знает --override-kv)")

    # реактивный fallback: метаданные прочитать не удалось, но stderr сказал
    if not _has_override_kv(model_args) and not _has_override_kv(cfg.bench_extra):
        detected = sp.get("kv_fallback") or _detect_pretokenizer_fallback(sp.get("error"))
        if detected:
            if not kv_ok():
                model_args = model_args + detected
                return bail(sp, " (нужен --override-kv, llama-bench его не знает)")
            LOG.say("  🔧 llama-bench: неизвестный пре-токенизатор → %s" % " ".join(detected))
            model_args = model_args + detected
            sp, ok = attempt(cfg.bench_extra)
            if ok:
                sp["model_args"] = model_args
                return sp
            if sp.get("kv_unsupported"):
                return bail(sp, " (llama-bench не знает --override-kv)")

    # лесенка оффлоада имеет смысл только при проблеме памяти, не словаря
    if (sp.get("kv_fallback") or _bench_has_ngl(cfg.bench_extra)
            or not sp.get("load_error")):
        return bail(sp, " (rc=%s)" % sp.get("rc"))

    ladder = [n for n in cfg.ngl_ladder if n < 999]
    upper = 99
    best, last = None, sp
    for i, n in enumerate(ladder):
        sp, ok = attempt(cfg.bench_extra + ["-ngl", str(n)])
        if ok:
            best = (n, sp)
            break
        last = sp
        if not sp.get("load_error"):
            break
        upper = n
        if i + 1 < len(ladder):
            LOG.warn("llama-bench: загрузка не удалась — пробую -ngl %d (%d/%d)"
                     % (ladder[i + 1], i + 1, len(ladder)))
    if best is None:
        last["error"] += " (rc=%s)" % last.get("rc")
        last["model_args"] = model_args
        return last

    n_work, sp_best = best
    lo, hi = n_work, upper
    while hi - lo > 1:
        mid = (lo + hi) // 2
        sp, ok = attempt(cfg.bench_extra + ["-ngl", str(mid)])
        if ok:
            lo, sp_best = mid, sp
        else:
            hi = mid
    n_work = lo
    if n_work != best[0]:
        LOG.say("  ⏱ llama-bench: оптимум -ngl %d (лесенка нашла %d)" % (n_work, best[0]))
    else:
        LOG.say("  ⏱ llama-bench: измерено с -ngl %d (дефолтный оффлоад не влез)" % n_work)
    sp_best["model_args"] = model_args
    return sp_best

# ============================ Go: окружение и грейд ============================
def go_bin():
    return shutil.which("go")


def gofmt_bin():
    p = shutil.which("gofmt")
    if p:
        return p
    g = go_bin()
    if g:
        cand = Path(g).parent / "gofmt"
        if cand.exists():
            return str(cand)
    return None


_RACE_OK = None


def race_available():
    global _RACE_OK
    if _RACE_OK is None:
        cc = any(shutil.which(x) for x in ("gcc", "clang", "cc"))
        sysok = sys.platform.startswith("linux") or sys.platform == "darwin"
        arch = platform.machine().lower() in ("x86_64", "amd64", "aarch64", "arm64")
        _RACE_OK = bool(go_bin() and cc and sysok and arch)
    return _RACE_OK


def go_env(ws, cache, cgo=False):
    # T-050: GOPATH/GOCACHE/HOME обязаны быть абсолютными — go отказывается
    # работать с относительным GOPATH ("GOPATH entry is relative").
    ws = Path(ws).resolve(); cache = Path(cache).resolve()
    # T-050: safe_sh ставит TMPDIR=ws; если ws совпадает с TMPDIR, go считает
    # каталог "system temp root" и игнорирует go.mod (golang.org/issue/26708).
    # Поднимаем TMPDIR на уровень выше ws — модуль снова находится.
    gotmp = ws / ".gotmp"; gotmp.mkdir(exist_ok=True)
    return {"GOFLAGS": "-mod=mod", "GOPROXY": "off", "GOSUMDB": "off", "GOTOOLCHAIN": "local",
            "GOCACHE": str(cache), "GOPATH": str(ws / ".gopath"), "HOME": str(ws),
            "TMPDIR": str(ws.parent), "GOTMPDIR": str(gotmp),
            # ISSUES #3: go-телеметрия пишет в $HOME/Library/... — без этого
            # флага мусор попадает в снапшот final_files артефактов прогона.
            "GOTELEMETRY": "off", "CGO_ENABLED": "1" if cgo else "0", "GO111MODULE": "on"}


def go_module(ws, files):
    ws = Path(ws); ws.mkdir(parents=True, exist_ok=True)
    (ws / "go.mod").write_text("module skillbench\ngo 1.21\n", encoding="utf-8")
    for n, t in files.items():
        p = ws / n; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(t, encoding="utf-8")


BUILD_ERR_RE = re.compile(
    r"(undefined:|syntax error|cannot use|declared and not used|imported and not used|"
    r"expected |not enough arguments|too many arguments|cannot convert|missing return|"
    r"redeclared|unknown field|does not implement|found packages)")
CACHE_ERR_RE = re.compile(r"(build cache|cache entry|trim cache|GOCACHE)", re.I)


def go_test(ws, cache, timeout=240, race=False, _retry=True):
    race_used = bool(race and race_available())
    note = ""
    if race and not race_used:
        note = "race недоступен (нет C-компилятора или платформа), прогон без -race"
    if race_used:
        timeout = max(timeout, 480)

    def _run(use_race):
        argv = [go_bin(), "test", "-json", "-count=1"]
        if use_race:
            argv.append("-race")
        argv.append("./...")
        return run_cmd(argv, cwd=ws, timeout=timeout, extra_env=go_env(ws, cache, cgo=use_race))

    r = _run(race_used)
    if race_used and r["rc"] != 0 and re.search(r"-race requires cgo|not supported|no such tool",
                                                (r["err"] or ""), re.I):
        race_used = False
        note = "race не поддерживается тулчейном, повтор без -race"
        r = _run(False)
    tests, berr, out = {}, [], []
    for line in r["out"].splitlines():
        try:
            ev = json.loads(line)
        except Exception:
            continue
        act, name = ev.get("Action"), ev.get("Test")
        if act in ("pass", "fail", "skip") and name:
            tests[name] = act
        txt = ev.get("Output", "")
        if act == "build-fail" or (act == "output" and BUILD_ERR_RE.search(txt)):
            if txt.strip():
                berr.append(txt.rstrip())
        if act == "output" and txt.strip():
            out.append(txt.rstrip())
    if (not tests and r["rc"] != 0 and not r["timeout"] and not berr and _retry
            and CACHE_ERR_RE.search((r["err"] or "") + "\n" + (r["out"] or ""))):
        return go_test(ws, cache, timeout=timeout, race=race, _retry=False)
    data_race = "DATA RACE" in (r["out"] or "")
    ok = r["rc"] == 0 and tests and all(v == "pass" for v in tests.values())
    return {"ok": bool(ok), "rc": r["rc"], "tests": tests,
            "passed": sum(1 for v in tests.values() if v == "pass"), "total": len(tests),
            "build_errors": berr[:6], "output": "\n".join(out[-20:]),
            "stderr": (r["err"] or "").strip()[-500:], "timeout": r["timeout"],
            "race": race_used, "race_note": note, "data_race": data_race}


def warm_go_cache(cache, use_race=False):
    with tempfile.TemporaryDirectory(prefix="skillwarm_") as td:
        go_module(td, {
            "warm.go": "package warm\nfunc One() int { return 1 }\n",
            "warm_test.go": 'package warm\nimport "testing"\n'
                            'func TestOne(t *testing.T) { if One() != 1 { t.Fatal("1") } }\n'})
        t0 = time.time()
        r = go_test(td, cache, race=use_race, _retry=False)
        return r["ok"], time.time() - t0


# ============================ Извлечение кода Go ============================
FENCE_OPEN = re.compile(r"^[ \t]*(`{3,}|~{3,})[ \t]*([A-Za-z0-9_+\-.]*)[^\n]*(?:\n|$)", re.M)
GO_LANGS = {"go", "golang", "go-lang"}


def fenced_blocks(text):
    out, pos = [], 0
    while True:
        m = FENCE_OPEN.search(text, pos)
        if not m:
            break
        marker, lang = m.group(1), (m.group(2) or "").lower()
        body_start = m.end()
        close = re.compile(r"^[ \t]*%s{%d,}[ \t]*$" % (re.escape(marker[0]), len(marker)), re.M)
        c = close.search(text, body_start)
        if c:
            out.append((lang, text[body_start:c.start()], True)); pos = c.end()
        else:
            out.append((lang, text[body_start:], False)); pos = len(text)
    return out


def _go_trim(code):
    lines = code.splitlines()
    start = next((i for i, l in enumerate(lines) if re.match(r"\s*package\s+\w+", l)), None)
    if start is None:
        return code.strip()
    end = max((i for i, l in enumerate(lines) if l.rstrip() == "}"), default=len(lines) - 1)
    if end < start:
        end = len(lines) - 1
    return "\n".join(lines[start:end + 1]).strip()


def _gofmt_ok(code):
    gb = gofmt_bin()
    if not gb:
        return None
    r = run_cmd([gb, "-e"], timeout=30, input_text=code)
    if r["rc"] == 127:
        return None
    return r["rc"] == 0


def _candidates(text):
    blocks = fenced_blocks(text)
    tagged = [b for l, b, c in blocks if l in GO_LANGS]
    untagged = [b for l, b, c in blocks if not l]
    other = [b for l, b, c in blocks if l and l not in GO_LANGS]
    cands = []

    def add(body, why):
        body = (body or "").strip("\n")
        if body.strip() and body not in [c[0] for c in cands]:
            cands.append((body, why))

    if tagged:
        add(max(tagged, key=len), "самый длинный ```go блок")
    if len(tagged) > 1:
        add("\n".join(tagged), "склейка %d блоков go" % len(tagged))
    if untagged:
        add(max(untagged, key=len), "самый длинный блок без языка")
    if len(untagged) > 1:
        add("\n".join(untagged), "склейка %d блоков без языка" % len(untagged))
    if other:
        add(max(other, key=len), "блок с другой меткой языка")
    m = re.search(r"^[ \t]*package\s+\w+", text, re.M)
    if m:
        add(text[m.start():], "сырой текст от 'package'")
    add(text, "текст как есть")
    return cands


def extract_code_with_diag(text, expect_pkg=None):
    if not text or not text.strip():
        return "", "пустой ответ", {}
    variants = []
    for body, why in _candidates(text):
        variants.append((body, why))
        trimmed = _go_trim(body)
        if trimmed and trimmed != body.strip():
            variants.append((trimmed, why + " + обрезка прозы"))
    best, best_key, best_meta = None, -1, {}
    fallback, fallback_meta = None, {}
    for body, why in variants:
        m = re.search(r"^\s*package\s+(\w+)", body, re.M)
        pkg = m.group(1) if m else ""
        has_src = bool(pkg)
        match = bool(expect_pkg) and pkg == expect_pkg
        syntax = _gofmt_ok(body) if has_src else False
        key = (2 if syntax else 0) + (1 if match else 0)
        meta = {"strategy": why, "syntax_ok": syntax, "package": pkg}
        if has_src and fallback is None:
            fallback, fallback_meta = body, meta
        if key > best_key:
            best, best_key, best_meta = body, key, meta
    if best is not None and best_key >= 2:
        code, meta = best, best_meta
    elif fallback is not None:
        code, meta = fallback, fallback_meta
    else:
        code, meta = variants[0][0], {"strategy": variants[0][1], "syntax_ok": False}
    diag = "извлечено: %s" % meta.get("strategy", "?")
    if meta.get("syntax_ok") is False:
        diag += "; gofmt: синтаксис не разобран"
    elif meta.get("syntax_ok") is None:
        diag += "; gofmt недоступен"
    if expect_pkg and meta.get("package") and meta["package"] != expect_pkg:
        diag += "; package %s вместо %s" % (meta["package"], expect_pkg)
    return code.strip(), diag, meta


def check_response_format(response):
    if not response or not response.strip():
        return False, "пустой ответ"
    if "```" not in response and "package " not in response:
        return False, "не найден код Go (нет ``` или 'package ')"
    return True, "OK"


# ============================ Кодинг HTML ============================
HTML_LANGS = {"html", "htm", "xhtml"}
HTML_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input",
             "link", "meta", "param", "source", "track", "wbr"}


class _HTMLDoc(HTMLParser):
    """Структурный разбор HTML: элементы с атрибутами/текстом/предками,
    doctype и ошибки баланса тегов. Без браузера и внешних зависимостей."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.doctype = ""
        self.elements = []
        self.errors = []
        self._stack = []

    def handle_decl(self, decl):
        if decl.lower().startswith("doctype"):
            self.doctype = decl.lower()

    def _add(self, tag, attrs):
        el = {"tag": tag,
              "attrs": {k.lower(): (v if v is not None else "") for k, v in attrs},
              "text": "", "anc": list(self._stack)}
        self.elements.append(el)
        return len(self.elements) - 1

    def handle_starttag(self, tag, attrs):
        idx = self._add(tag, attrs)
        if tag not in HTML_VOID:
            self._stack.append(idx)

    def handle_startendtag(self, tag, attrs):
        self._add(tag, attrs)

    def handle_endtag(self, tag):
        if tag in HTML_VOID:
            return
        open_tags = [self.elements[i]["tag"] for i in self._stack]
        if tag not in open_tags:
            self.errors.append("непарный </%s>" % tag)
            return
        if open_tags[-1] != tag:
            self.errors.append("неверная вложенность </%s>" % tag)
        while self._stack and self.elements[self._stack[-1]]["tag"] != tag:
            self._stack.pop()
        if self._stack:
            self._stack.pop()

    def handle_data(self, data):
        for i in self._stack:
            self.elements[i]["text"] += data

    def finish(self):
        self.close()
        for i in self._stack:
            self.errors.append("не закрыт <%s>" % self.elements[i]["tag"])
        self._stack = []


def parse_html(code):
    doc = _HTMLDoc()
    try:
        doc.feed(code or "")
        doc.finish()
    except Exception as e:
        doc.errors.append("парсер: %s" % e)
    return doc


def _ht_els(doc, tag):
    return [(i, e) for i, e in enumerate(doc.elements) if e["tag"] == tag]


def _ht_txt(e):
    return " ".join((e.get("text") or "").split())


def _ht_in(doc, i, tag):
    return any(doc.elements[a]["tag"] == tag for a in doc.elements[i]["anc"])


def _ht_child_of(doc, i, parent_idx):
    return parent_idx in doc.elements[i]["anc"]


def _grade_html_skeleton(doc):
    htmls = _ht_els(doc, "html")
    metas = _ht_els(doc, "meta")
    titles = _ht_els(doc, "title")
    h1s = _ht_els(doc, "h1")
    ps = [e for i, e in _ht_els(doc, "p") if _ht_txt(e)]
    return {
        "doctype": bool(re.fullmatch(r"doctype\s+html", doc.doctype or "")),
        "lang": bool(htmls) and htmls[0][1]["attrs"].get("lang", "").lower() == "ru",
        "charset": any(e["attrs"].get("charset", "").lower().replace("-", "") == "utf8"
                       for i, e in metas),
        "title": bool(titles) and _ht_txt(titles[0][1]) == "Отчёт",
        "h1": len(h1s) == 1 and _ht_txt(h1s[0][1]) == "Итоги проверки",
        "paragraphs": len(ps) >= 2,
        "balanced": not doc.errors,
    }


def _grade_html_form(doc):
    forms = [e for i, e in _ht_els(doc, "form")]
    form_ok = any(e["attrs"].get("action") == "/register"
                  and e["attrs"].get("method", "").lower() == "post" for e in forms)
    inputs = {}
    for i, e in _ht_els(doc, "input"):
        n = e["attrs"].get("name")
        if n:
            inputs[n] = e["attrs"]

    def req(n, t):
        a = inputs.get(n) or {}
        return a.get("type", "text").lower() == t and "required" in a

    labels = {}
    for i, e in _ht_els(doc, "label"):
        f = e["attrs"].get("for")
        if f:
            labels[f] = _ht_txt(e)

    def labeled(n):
        a = inputs.get(n) or {}
        i = a.get("id", "")
        return bool(i) and bool(labels.get(i))

    try:
        ml = int((inputs.get("pass") or {}).get("minlength", "0"))
    except ValueError:
        ml = 0
    submit = any(e["attrs"].get("type", "submit").lower() == "submit"
                 and "Создать" in _ht_txt(e) for i, e in _ht_els(doc, "button"))
    return {"form": form_ok,
            "login": req("login", "text"),
            "email": req("email", "email"),
            "password": req("pass", "password") and ml >= 8,
            "labels": all(labeled(n) for n in ("login", "email", "pass")),
            "submit": submit,
            "balanced": not doc.errors}


_HTML_TABLE_ROWS = [["Базовый", "100", "1 мес"],
                    ["Стандарт", "250", "3 мес"],
                    ["Про", "600", "12 мес"]]


def _grade_html_table(doc):
    caps = _ht_els(doc, "caption")
    ths = [_ht_txt(e) for i, e in _ht_els(doc, "th") if _ht_in(doc, i, "thead")]
    rows = []
    for ti, tr in _ht_els(doc, "tr"):
        if not _ht_in(doc, ti, "tbody"):
            continue
        cells = [_ht_txt(e) for ci, e in _ht_els(doc, "td") if ti in e["anc"]]
        rows.append(cells)
    return {"caption": bool(caps) and _ht_txt(caps[0][1]) == "Тарифы",
            "structure": bool(_ht_els(doc, "thead")) and bool(_ht_els(doc, "tbody")),
            "head": ths == ["Тариф", "Цена", "Срок"],
            "rows": rows == _HTML_TABLE_ROWS,
            "balanced": not doc.errors}


_HTML_NAV_WANT = {"#intro": "Введение", "#usage": "Использование", "#faq": "Вопросы"}


def _grade_html_semantic(doc):
    navs = _ht_els(doc, "nav")
    nav_in_header = any(_ht_in(doc, i, "header") for i, e in navs)
    links = {}
    for i, e in _ht_els(doc, "a"):
        if _ht_in(doc, i, "nav"):
            links[e["attrs"].get("href", "")] = _ht_txt(e)
    lis = [i for i, e in _ht_els(doc, "li") if _ht_in(doc, i, "nav")]
    alist = _ht_els(doc, "a")
    list_ok = len(lis) == 3 and all(any(_ht_child_of(doc, ai, li) for ai, e in alist)
                                    for li in lis)
    sec_ok = True
    for href in _HTML_NAV_WANT:
        sid = href[1:]
        secs = [(i, e) for i, e in _ht_els(doc, "section")
                if e["attrs"].get("id") == sid and _ht_in(doc, i, "main")]
        if not secs or not any(_ht_child_of(doc, hi, secs[0][0])
                               for hi, e in _ht_els(doc, "h2")):
            sec_ok = False
    h1s = _ht_els(doc, "h1")
    return {"landmarks": bool(_ht_els(doc, "header")) and nav_in_header
                         and bool(_ht_els(doc, "main")) and bool(_ht_els(doc, "footer")),
            "list": list_ok,
            "nav_links": links == _HTML_NAV_WANT,
            "sections": sec_ok,
            "h1_once": len(h1s) == 1,
            "balanced": not doc.errors}


HTML_HDR = ("Ты пишешь HTML. Верни ТОЛЬКО полный HTML-файл целиком, без пояснений и без "
            "обрамления backtick. Документ должен быть валидным: все теги закрыты, "
            "вложенность корректна.\n")

HTML_TASKS = [
    {"id": "html_skeleton", "cat": "html", "difficulty": "easy", "quick": True,
     "max_tokens": 700, "grade": _grade_html_skeleton,
     "prompt": HTML_HDR + textwrap.dedent("""\
         HTML5-документ: doctype, <html lang="ru">, <head> с <meta charset="utf-8">
         и <title>Отчёт</title>, <body> с единственным <h1>Итоги проверки</h1>
         и не менее двух абзацев <p> с осмысленным текстом о проверке сервера."""),
     },
    {"id": "html_form", "cat": "html", "difficulty": "medium",
     "max_tokens": 1200, "grade": _grade_html_form,
     "prompt": HTML_HDR + textwrap.dedent("""\
         Страница регистрации: <form action="/register" method="post"> с тремя полями:
         input type="text" name="login" (обязательное), input type="email" name="email"
         (обязательное), input type="password" name="pass" (обязательное, minlength="8").
         У каждого input свой id и связанный <label for="..."> с текстом.
         Кнопка <button type="submit">Создать аккаунт</button>.
         Полный документ с doctype, head (charset utf-8, title) и body."""),
     },
    {"id": "html_table", "cat": "html", "difficulty": "medium",
     "max_tokens": 1200, "grade": _grade_html_table,
     "prompt": HTML_HDR + textwrap.dedent("""\
         Страница с таблицей тарифов: <table> с <caption>Тарифы</caption>,
         <thead> с одной строкой из трёх <th>: Тариф, Цена, Срок;
         <tbody> ровно с тремя строками <tr> по три <td>:
         Базовый | 100 | 1 мес; Стандарт | 250 | 3 мес; Про | 600 | 12 мес.
         Полный документ с doctype, head (charset utf-8, title) и body."""),
     },
    {"id": "html_semantic", "cat": "html", "difficulty": "hard",
     "max_tokens": 1600, "grade": _grade_html_semantic,
     "prompt": HTML_HDR + textwrap.dedent("""\
         Семантическая страница документации: <header> с единственным <h1>Документация</h1>
         и <nav>, внутри nav — <ul> ровно из трёх <li>, в каждом <a>:
         href="#intro" текст Введение, href="#usage" текст Использование,
         href="#faq" текст Вопросы. <main> с тремя <section id="intro|usage|faq">,
         в каждой <h2> и абзац. <footer> с абзацем. Полный документ с doctype и head."""),
     },
]


def extract_html_with_diag(text):
    if not text or not text.strip():
        return "", "пустой ответ"
    cands = []
    blocks = fenced_blocks(text)
    tagged = [b for l, b, c in blocks if l in HTML_LANGS]
    untagged = [b for l, b, c in blocks if not l and "<html" in b.lower()]
    other = [b for l, b, c in blocks if l and l not in HTML_LANGS and "<html" in b.lower()]

    def add(body, why):
        body = (body or "").strip("\n")
        if body.strip() and body not in [c[0] for c in cands]:
            cands.append((body, why))

    if tagged:
        add(max(tagged, key=len), "самый длинный ```html блок")
    if untagged:
        add(max(untagged, key=len), "блок без языка")
    if other:
        add(max(other, key=len), "блок с другой меткой языка")
    low = text.lower()
    start = low.find("<!doctype")
    if start < 0:
        start = low.find("<html")
    if start >= 0:
        end = low.rfind("</html>")
        body = text[start:end + len("</html>")] if end > start else text[start:]
        add(body, "сырой текст от doctype/<html>")
    add(text, "текст как есть")

    def key(body):
        b = body.lower()
        return (2 if "<html" in b else 0) + (1 if "</html>" in b else 0)

    best = max(cands, key=lambda c: key(c[0]))
    return best[0].strip(), "извлечено: %s" % best[1]


def run_html_task(chat, task, cfg, workroot):
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        r, meta = ask_code(chat, [{"role": "user", "content": task["prompt"]}],
                           task["max_tokens"], cfg)
    except ChatError as e:
        return infra_result(task, e)
    src = r.get("content") or ""
    common = {"elapsed": time.time() - t0, "response": src[:4000],
              "reasoning_chars": len(r.get("reasoning") or ""), "finish": r.get("finish"),
              "usage": r.get("usage"), "truncated": meta["truncated"],
              "retried_truncation": meta["retried_truncation"], "attempts": meta["attempts"],
              "token_budget": meta["budget"]}
    trunc_note = " [обрезано по max_tokens]" if meta["truncated"] else ""
    if not src.strip():
        return base_result(task, status="empty_content",
                           detail="пустой content" + trunc_note, **common)
    low = src.lower()
    if "<html" not in low and "<!doctype" not in low:
        return base_result(task, status="wrong_format",
                           detail="не найден HTML (нет <html>/<!doctype>)" + trunc_note, **common)
    code, diag = extract_html_with_diag(src)
    doc = parse_html(code)
    checks = task["grade"](doc)
    ok = all(checks.values())
    score = sum(1 for v in checks.values() if v) / len(checks)
    bad = ", ".join(k for k, v in checks.items() if not v) or "все проверки"
    detail = bad + trunc_note
    if doc.errors:
        detail += " | " + "; ".join(doc.errors[:3])
    if not ok:
        LOG.fail("html %s: %s" % (task["id"], detail))
    (ws / "solution.html").write_text(code, encoding="utf-8")
    out = base_result(task, ok=ok, score=score, detail=detail, checks=checks,
                      code=code[:8000], extract_diag=diag, html_errors=doc.errors[:6], **common)
    out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "cat": "html", "prompt": task["prompt"],
        "response": src, "code": code, "checks": checks, "html_errors": doc.errors})
    return out


# ============================ Long-context needle ============================
NEEDLE_HDR = ("Ниже — длинный список служебных записей. Найди в нём нужный факт и ответь "
              "РОВНО одним значением: без слов, пояснений и лишней пунктуации.\n")

_NEEDLE_SENTENCES = [
    "В отчёте за {y} год отдел {d} обработал {n} заявок со средним временем {t} минут.",
    "Сотрудник {e} из офиса {o} завершил проект {p} на {m} рабочих дней раньше срока.",
    "Сервер {s} в регионе {r} принял {q} запросов с p99-задержкой {l} мс.",
    "Клиент {c} приобрёл продукт {x} в количестве {k} единиц на сумму {v} рублей.",
    "Коммит {h} в репозиторий {repo} исправил {b} багов и добавил {f} тестов.",
]
_NEEDLE_FACTS = [
    {"fact": "Служебная запись: заказ клиента Иванов И.И. имеет номер ORDER-42-ALPHA.",
     "q": "Какой номер заказа у клиента Иванов И.И.?", "a": "ORDER-42-ALPHA"},
    {"fact": "Служебная запись: проект, закрытый Петровым А.А. 17 марта, имеет код PRJ-ZETA-777.",
     "q": "Какой код проекта закрыл Петров А.А. 17 марта?", "a": "PRJ-ZETA-777"},
    {"fact": "Служебная запись: сервер gamma-eu показал p99-задержку 41 мс.",
     "q": "Какую p99-задержку показал сервер gamma-eu?", "a": "41 мс"},
    {"fact": "Служебная запись: клиент Сидоров С.С. потратил 18430 рублей.",
     "q": "Сколько рублей потратил клиент Сидоров С.С.?", "a": "18430 рублей"},
    {"fact": "Служебная запись: коммит a9f3c1e в репозиторий backend-core добавил 12 тестов.",
     "q": "Какой хэш коммита добавил 12 тестов в репозиторий backend-core?", "a": "a9f3c1e"},
]
_NEEDLE_DEPT = ["аналитики", "продаж", "поддержки", "логистики", "разработки"]
_NEEDLE_OFFICE = ["Москва", "Берлин", "Алматы", "Тбилиси", "Ереван"]
_NEEDLE_REGION = ["eu-west", "us-east", "asia-south", "ru-central"]


def _det_hash(seed, i):
    h = hashlib.sha1(("%s:%d" % (seed, i)).encode()).hexdigest()
    return int(h[:8], 16)


def _needle_sentence(seed, i):
    return _NEEDLE_SENTENCES[i % len(_NEEDLE_SENTENCES)].format(
        y=2015 + (i % 10), d=_NEEDLE_DEPT[i % len(_NEEDLE_DEPT)],
        n=100 + _det_hash(seed, i) % 9000, t=5 + _det_hash(seed, i + 1) % 120,
        e="сотрудник-%d" % (i % 50), o=_NEEDLE_OFFICE[i % len(_NEEDLE_OFFICE)],
        p="PRJ-%s-%d" % (chr(65 + i % 26), 100 + i),
        m=1 + _det_hash(seed, i + 2) % 30,
        s="srv-%s-%d" % (chr(97 + i % 6), i % 9),
        r=_NEEDLE_REGION[i % len(_NEEDLE_REGION)],
        q=1000 + _det_hash(seed, i + 3) % 90000,
        l=10 + _det_hash(seed, i + 4) % 500,
        c="клиент-%d" % (i % 80), x="продукт-%s" % chr(65 + i % 20),
        k=1 + _det_hash(seed, i + 5) % 20, v=100 + _det_hash(seed, i + 6) % 50000,
        h=hashlib.sha1(("%s:%d" % (seed, i)).encode()).hexdigest()[:7],
        repo=["core", "api", "web", "ml"][i % 4],
        b=_det_hash(seed, i + 7) % 15, f=_det_hash(seed, i + 8) % 30)


def tokenize_count(chat, text):
    try:
        d = http_json(chat.base + "/tokenize", {"content": text}, timeout=60)
    except Exception:
        return None
    toks = d.get("tokens")
    if isinstance(toks, list):
        return len(toks)
    for k in ("n_tokens", "count"):
        if isinstance(d.get(k), int):
            return int(d[k])
    return None


def build_filler(target_tokens, seed="needle", tokenize_fn=None, block=32):
    target = max(64, int(target_tokens))

    def ntok(text):
        n = tokenize_fn(text) if tokenize_fn else None
        return int(n) if n else max(1, len(text) // 4)

    parts, total, i = [], 0, 0
    while i < 20000:
        chunk = [_needle_sentence(seed, i + j) for j in range(block)]
        n = ntok(" ".join(chunk))
        if total + n >= target:
            for s in chunk:
                sn = ntok(s)
                if total + sn > target:
                    break
                parts.append(s); total += sn
            break
        parts.extend(chunk); total += n; i += block
    return " ".join(parts), total


def build_needle_payload(filler, fact_text, insert_pos=0.5):
    words = filler.split()
    if not words:
        return fact_text
    pos = max(0, min(len(words), int(len(words) * float(insert_pos))))
    words.insert(pos, fact_text)
    return " ".join(words)


def _needle_norm(s):
    s = (s or "").strip().strip("\"'`«»“”„").strip()
    s = s.replace("ё", "е").replace("Ё", "Е").lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .;,!:")


def _needle_eq(got, want):
    g, w = _needle_norm(got), _needle_norm(want)
    if not g:
        return False
    if g == w or g.replace(" ", "") == w.replace(" ", ""):
        return True
    # T-050: модели извлекают число верно, но опускают единицу («41» vs «41 мс»,
    # «18430» vs «18430 рублей») — факт найден, принимаем числовую форму,
    # если числовое ядро эталона совпадает и единиц в ответе нет.
    wn = re.match(r"^(\d+(?:[.,]\d+)?)\s*\S+$", w)
    if wn and re.match(r"^\d+(?:[.,]\d+)?$", g):
        return g.replace(",", ".") == wn.group(1).replace(",", ".")
    return False


NEEDLE_TASKS = [
    {"id": "needle_4k", "cat": "needle", "difficulty": "easy", "quick": True,
     "target_tokens": 4000, "pos": 0.5, "fact": 0, "max_tokens": 64},
    {"id": "needle_8k", "cat": "needle", "difficulty": "medium",
     "target_tokens": 8000, "pos": 0.5, "fact": 2, "max_tokens": 64},
    {"id": "needle_16k", "cat": "needle", "difficulty": "hard",
     "target_tokens": 16000, "pos": 0.7, "fact": 4, "max_tokens": 64},
    {"id": "needle_32k", "cat": "needle", "difficulty": "hard",
     "target_tokens": 32000, "pos": 0.25, "fact": 1, "max_tokens": 64},
    {"id": "needle_64k", "cat": "needle", "difficulty": "hard",
     "target_tokens": 64000, "pos": 0.5, "fact": 3, "max_tokens": 64},
    {"id": "needle_128k", "cat": "needle", "difficulty": "hard",
     "target_tokens": 128000, "pos": 0.85, "fact": 2, "max_tokens": 64},
]


def run_needle_task(chat, task, cfg, workroot):
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ctx = int(getattr(cfg, "ctx_tokens", 0) or 0)
    target = int(task["target_tokens"])
    reserve = int(task["max_tokens"]) + 256
    note = ""
    if ctx:
        budget = max(0, ctx - reserve)
        if target > budget:
            if budget < target * 0.5:
                return base_result(task, status="skip",
                                   detail="ctx/слот %d мал для %d токенов" % (ctx, target))
            note = " [объём %d→%d под ctx %d]" % (target, budget, ctx)
            target = budget
    tok_fn = (lambda s: tokenize_count(chat, s)) if tokenize_count(chat, "проба") else None
    filler, approx = build_filler(target, seed=task["id"], tokenize_fn=tok_fn)
    fact = _NEEDLE_FACTS[int(task.get("fact", 0)) % len(_NEEDLE_FACTS)]
    payload = build_needle_payload(filler, fact["fact"], insert_pos=task.get("pos", 0.5))
    user = NEEDLE_HDR + payload + "\nВопрос: " + fact["q"]
    depth = tokenize_count(chat, user) or approx
    try:
        r = chat_ask(chat, [{"role": "user", "content": user}], task["max_tokens"], cfg,
                     timeout=REQ_TIMEOUT_MAX)
    except ChatError as e:
        return infra_result(task, e)
    src = (r.get("content") or "").strip()
    ok = _needle_eq(src, fact["a"])
    ptok = (r.get("usage") or {}).get("prompt_tokens") or depth
    detail = "ответ='%s' | ждали '%s' | %s ток., %.0fс%s" % (
        src[:60], fact["a"], ptok, r.get("elapsed") or 0.0, note)
    if not ok:
        LOG.fail("needle %s: '%s' != '%s'" % (task["id"], src[:80], fact["a"]))
    out = base_result(task, ok=ok, score=1.0 if ok else 0.0, detail=detail,
                      checks={"exact_match": ok},
                      needle_answer=fact["a"], given_answer=src[:200],
                      actual_tokens=ptok, target_tokens=target, filler_tokens=approx,
                      ctx_tokens=ctx, elapsed=time.time() - t0,
                      finish=r.get("finish"), usage=r.get("usage") or {},
                      truncated=r.get("finish") == "length", response=src[:2000])
    out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "cat": "needle", "prompt": user,
        "expected": fact["a"], "answer": src, "ok": ok, "depth_tokens": ptok,
        "target_tokens": target, "usage": r.get("usage") or {}})
    return out


# ============================ Structured output ============================
def _js_type_ok(value, t):
    if t == "string":  return isinstance(value, str)
    if t == "number":  return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "integer":
        if isinstance(value, bool): return False
        if isinstance(value, int): return True
        return isinstance(value, float) and float(value).is_integer()
    if t == "boolean": return isinstance(value, bool)
    if t == "array":   return isinstance(value, list)
    if t == "object":  return isinstance(value, dict)
    if t == "null":    return value is None
    return True


def validate_json_schema(obj, schema):
    errs = []

    def walk(v, sch, path):
        if sch is True or sch == {}:
            return
        if sch is False:
            errs.append("%s: запрещено схемой" % path); return
        if not isinstance(sch, dict):
            return
        if "const" in sch and v != sch["const"]:
            errs.append("%s: %r != const %r" % (path, v, sch["const"]))
        if "enum" in sch and v not in sch["enum"]:
            errs.append("%s: %r вне enum %r" % (path, v, sch["enum"]))
        t = sch.get("type")
        types = t if isinstance(t, list) else ([t] if t else [])
        if types and not any(_js_type_ok(v, tt) for tt in types):
            errs.append("%s: ожидался %s, получен %s" % (path, "|".join(types), type(v).__name__))
            return
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if "minimum" in sch and v < sch["minimum"]:
                errs.append("%s: %r < minimum %r" % (path, v, sch["minimum"]))
            if "maximum" in sch and v > sch["maximum"]:
                errs.append("%s: %r > maximum %r" % (path, v, sch["maximum"]))
        if isinstance(v, str):
            if "minLength" in sch and len(v) < sch["minLength"]:
                errs.append("%s: короче %d" % (path, sch["minLength"]))
            if "maxLength" in sch and len(v) > sch["maxLength"]:
                errs.append("%s: длиннее %d" % (path, sch["maxLength"]))
            if "pattern" in sch:
                try:
                    if not re.search(sch["pattern"], v):
                        errs.append("%s: %r не соответствует pattern" % (path, v))
                except re.error:
                    pass
        if isinstance(v, dict):
            for k in sch.get("required", []):
                if k not in v:
                    errs.append("%s: нет обязательного поля '%s'" % (path, k))
            props = sch.get("properties") or {}
            addl = sch.get("additionalProperties", True)
            for k, vv in v.items():
                if k in props:
                    walk(vv, props[k], "%s.%s" % (path, k))
                elif addl is False:
                    errs.append("%s: лишнее поле '%s'" % (path, k))
                elif isinstance(addl, dict):
                    walk(vv, addl, "%s.%s" % (path, k))
        if isinstance(v, list):
            it = sch.get("items")
            if isinstance(it, list):
                for i, vv in enumerate(v):
                    if i < len(it):
                        walk(vv, it[i], "%s[%d]" % (path, i))
            elif it is not None:
                for i, vv in enumerate(v):
                    walk(vv, it, "%s[%d]" % (path, i))
            if "minItems" in sch and len(v) < sch["minItems"]:
                errs.append("%s: массив короче %d" % (path, sch["minItems"]))
            if "maxItems" in sch and len(v) > sch["maxItems"]:
                errs.append("%s: массив длиннее %d" % (path, sch["maxItems"]))
        for sub in sch.get("allOf") or []:
            walk(v, sub, path)
        if sch.get("anyOf"):
            if not any(validate_json_schema(v, sub)[0] for sub in sch["anyOf"]):
                errs.append("%s: не подходит ни под один anyOf" % path)
        if sch.get("oneOf"):
            n = sum(1 for sub in sch["oneOf"] if validate_json_schema(v, sub)[0])
            if n != 1:
                errs.append("%s: oneOf совпал %d раз" % (path, n))

    walk(obj, schema, "$")
    return (not errs), errs


def _extract_json(text):
    t = (text or "").strip()
    if not t:
        return None
    try:
        return json.loads(t)
    except Exception:
        pass
    m = re.search(r"```(?:json)?[ \t]*\n?(.*?)```", t, re.S | re.I)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except Exception:
            t = m.group(1).strip()
    for i, c in enumerate(t):
        if c not in "{[":
            continue
        close = "}" if c == "{" else "]"
        depth, instr, esc = 0, False, False
        for j in range(i, len(t)):
            ch = t[j]
            if instr:
                if esc: esc = False
                elif ch == "\\": esc = True
                elif ch == '"': instr = False
                continue
            if ch == '"': instr = True
            elif ch == c: depth += 1
            elif ch == close:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[i:j + 1])
                    except Exception:
                        break
    return None


def feature_supports_structured(chat, cfg=None):
    cached = getattr(chat, "_struct_ok", None)
    if cached is not None:
        return cached
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}},
              "required": ["ok"], "additionalProperties": False}
    rf = {"type": "json_schema",
          "json_schema": {"name": "probe", "strict": True, "schema": schema}}
    ok = False
    try:
        d = http_json(chat.url, {"model": chat.model,
                                 "messages": [{"role": "user", "content": 'Верни JSON {"ok": true}'}],
                                 "response_format": rf,
                                 "max_tokens": 32 + int(getattr(chat, "reasoning_extra", 0) or 0),
                                 "temperature": 0.0, "seed": chat.seed, "stream": False},
                      timeout=300)
        src = ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        obj = _extract_json(src)
        ok = obj is not None and validate_json_schema(obj, schema)[0]
    except Exception as e:
        LOG.warn("struct: json_schema не принят сервером (%s)" % str(e)[:80])
    chat._struct_ok = bool(ok)
    if not ok:
        LOG.warn("struct: response_format=json_schema не поддержан — категория будет пропущена")
    return chat._struct_ok


def _struct_list_values(obj):
    top = obj.get("top") if isinstance(obj, dict) else None
    want = [{"word": "дом", "count": 3}, {"word": "сад", "count": 2}, {"word": "лес", "count": 1}]
    return {"values": top == want}


STRUCT_TASKS = [
    {"id": "struct_person", "cat": "struct", "difficulty": "easy", "quick": True,
     "max_tokens": 256,
     "prompt": ("Извлеки данные о человеке из текста: 'Меня зовут Анна, мне 32 года, "
                "я живу в Москве и работаю инженером.' Ответ — строго по схеме."),
     "schema": {"type": "object",
                "properties": {"name": {"type": "string"},
                               "age": {"type": "integer", "minimum": 0, "maximum": 150},
                               "city": {"type": "string"},
                               "role": {"type": "string"}},
                "required": ["name", "age", "city", "role"], "additionalProperties": False},
     "checks": {"name": "Анна", "age": 32, "city": "Москва", "role": "инженер"}},
    {"id": "struct_metrics", "cat": "struct", "difficulty": "medium", "max_tokens": 400,
     "prompt": ("Посчитай метрики по отчёту: 'alpha: 200, 1200B; bravo: 503, 300B; "
                "alpha: 500, 800B; charlie: 200, 1500B; bravo: 200, 900B'. "
                "total_bytes — сумма байт ВСЕХ записей (включая ошибки), "
                "n_errors — число статусов >= 500, "
                "top_host — хост с наибольшей суммой байт по ВСЕМ его записям. "
                "Ответ — строго по схеме."),
     "schema": {"type": "object",
                "properties": {"total_bytes": {"type": "integer", "minimum": 0},
                               "n_errors": {"type": "integer", "minimum": 0},
                               "top_host": {"type": "string"}},
                "required": ["total_bytes", "n_errors", "top_host"],
                "additionalProperties": False},
     "checks": {"total_bytes": 4700, "n_errors": 2, "top_host": "alpha"}},
    {"id": "struct_list", "cat": "struct", "difficulty": "hard", "max_tokens": 600,
     "prompt": ('Строка: "дом дом дом сад сад лес". Посчитай частоты слов и верни top — '
                "ровно три объекта {word, count}, отсортированных по убыванию count. "
                "Ответ — строго по схеме."),
     "schema": {"type": "object",
                "properties": {"top": {"type": "array", "minItems": 3, "maxItems": 3,
                                       "items": {"type": "object",
                                                 "properties": {"word": {"type": "string"},
                                                                "count": {"type": "integer",
                                                                          "minimum": 1}},
                                                 "required": ["word", "count"],
                                                 "additionalProperties": False}}},
                "required": ["top"], "additionalProperties": False},
     "expect": _struct_list_values},
]


def run_struct_task(chat, task, cfg, workroot):
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    if not feature_supports_structured(chat, cfg):
        return base_result(task, status="skip", detail="сервер без response_format=json_schema")
    t0 = time.time()
    schema = task["schema"]
    rf = {"type": "json_schema",
          "json_schema": {"name": task["id"], "strict": True, "schema": schema}}
    try:
        r, meta = ask_code(chat, [{"role": "user", "content": task["prompt"]}],
                           task["max_tokens"], cfg, response_format=rf)
    except ChatError as e:
        return infra_result(task, e)
    src = (r.get("content") or "").strip()
    common = {"elapsed": time.time() - t0, "finish": r.get("finish"), "usage": r.get("usage"),
              "truncated": meta["truncated"], "attempts": meta["attempts"],
              "token_budget": meta["budget"], "response": src[:4000]}
    if not src:
        return base_result(task, status="empty_content", detail="пустой ответ",
                           checks={"parse": False, "schema": False, "values": False}, **common)
    obj = _extract_json(src)
    if obj is None:
        LOG.fail("struct %s: JSON не разобран" % task["id"])
        return base_result(task, ok=False, score=0.0, detail="JSON не разобран",
                           checks={"parse": False, "schema": False, "values": False}, **common)
    ok_schema, errs = validate_json_schema(obj, schema)
    if task.get("expect"):
        val_checks = {k: bool(v) for k, v in (task["expect"](obj) or {}).items()}
    else:
        val_checks = {k: (obj.get(k) == v) for k, v in (task.get("checks") or {}).items()}
    ok_vals = all(val_checks.values()) if val_checks else True
    ok = ok_schema and ok_vals
    score = 0.4 + (0.3 if ok_schema else 0.0) + (0.3 if ok_vals else 0.0)
    detail = "schema=%s values=%s" % ("ok" if ok_schema else "FAIL",
                                      "ok" if ok_vals else "FAIL")
    if errs:
        detail += " | " + "; ".join(errs[:3])
    if not ok:
        LOG.fail("struct %s: %s" % (task["id"], detail))
    out = base_result(task, ok=ok, score=score, detail=detail,
                      checks={"parse": True, "schema": ok_schema, "values": ok_vals, **val_checks},
                      parsed=obj, schema_errors=errs[:10], **common)
    out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "cat": "struct", "prompt": task["prompt"], "schema": schema,
        "response": src, "parsed": obj, "schema_errors": errs, "checks": out["checks"]})
    return out


# ============================ Function-calling ============================
TOOLS_FC_SCHEMA = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Получить прогноз погоды для города.",
        "parameters": {"type": "object",
                       "properties": {
                           "city": {"type": "string"},
                           "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                       "required": ["city", "units"]}}},
    {"type": "function", "function": {
        "name": "search_flights",
        "description": "Поиск рейсов.",
        "parameters": {"type": "object",
                       "properties": {
                           "from": {"type": "string"}, "to": {"type": "string"},
                           "date": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}$"},
                           "passengers": {"type": "integer", "minimum": 1}},
                       "required": ["from", "to", "date", "passengers"]}}},
    {"type": "function", "function": {
        "name": "create_reminder",
        "description": "Создать напоминание.",
        "parameters": {"type": "object",
                       "properties": {
                           "text": {"type": "string"},
                           "at":   {"type": "string", "description": "ISO-8601 datetime"}},
                       "required": ["text", "at"]}}},
]

TOOLS_FC_TASKS = [
    {"id": "fc_weather", "cat": "tools", "difficulty": "easy", "quick": True, "max_tokens": 160,
     "prompt": "Какая сейчас погода в Казани в градусах Цельсия? Вызови подходящий инструмент.",
     "want_tool": "get_weather", "want_args": {"city": "Казань", "units": "celsius"}},
    {"id": "fc_flights", "cat": "tools", "difficulty": "medium", "max_tokens": 192,
     "prompt": "Найди рейсы из Москвы в Ереван на 2026-12-15 для 2 пассажиров. Вызови инструмент.",
     "want_tool": "search_flights",
     "want_args": {"from": "Москва", "to": "Ереван", "date": "2026-12-15", "passengers": 2}},
    {"id": "fc_remind", "cat": "tools", "difficulty": "medium", "max_tokens": 192,
     "prompt": "Поставь напоминание 'позвонить маме' на 2026-12-02T10:00:00. Вызови инструмент.",
     "want_tool": "create_reminder",
     "want_args": {"text": "позвонить маме", "at": "2026-12-02T10:00:00"}},
]

_FC_ALIASES = {"казань": "kazan", "москва": "moscow", "ереван": "yerevan",
               "c": "celsius", "°c": "celsius", "metric": "celsius", "цельсий": "celsius",
               "f": "fahrenheit", "°f": "fahrenheit", "imperial": "fahrenheit"}


def _fc_norm(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = re.sub(r"\s+", " ", v.strip().strip("\"'`").replace("ё", "е").lower())
        if s in _FC_ALIASES:
            return _FC_ALIASES[s]
        if re.fullmatch(r"-?\d+(\.\d+)?", s):
            return float(s)
        m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})[t ](\d{2}:\d{2})(:\d{2})?(\.\d+)?"
                         r"(z|[+-]\d{2}:?\d{2})?", s)
        if m:
            return "%sT%s" % (m.group(1), m.group(2))
        return s
    return v


def _arg_similarity(got, want):
    if not isinstance(got, dict) or not isinstance(want, dict):
        return 0.0
    keys = set(got) | set(want)
    if not keys:
        return 1.0
    hit = sum(1 for k in keys
              if k in got and k in want and _fc_norm(got[k]) == _fc_norm(want[k]))
    return hit / len(keys)


def run_tools_task(chat, task, cfg, workroot):
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tools = TOOLS_FC_SCHEMA
    known = {t["function"]["name"]: t["function"] for t in tools}
    try:
        r, meta = ask_code(chat, [{"role": "user", "content": task["prompt"]}],
                           task["max_tokens"], cfg, tools=tools)
    except ChatError as e:
        return infra_result(task, e)
    common = {"elapsed": time.time() - t0, "finish": r.get("finish"), "usage": r.get("usage"),
              "truncated": meta["truncated"], "attempts": meta["attempts"],
              "response": (r.get("content") or "")[:2000]}
    calls = r.get("tool_calls") or []
    if not calls:
        LOG.fail("tools %s: модель не вызвала инструмент" % task["id"])
        out = base_result(task, ok=False, score=0.0, detail="нет tool_calls",
                          checks={"call": False, "single": False, "parse": False,
                                  "schema": False, "name": False, "args": False},
                          valid_call=False, arg_accuracy=0.0, got_tool="", got_args={},
                          want_tool=task["want_tool"], want_args=task["want_args"], **common)
        out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
            "task": task["id"], "cat": "tools", "prompt": task["prompt"],
            "tools": tools, "response": r.get("content") or "", "tool_calls": []})
        return out
    f = calls[0].get("function") or {}
    got_name = f.get("name") or ""
    raw = f.get("arguments")
    parse_ok, parsed = True, {}
    try:
        parsed = json.loads(raw or "{}")
        if not isinstance(parsed, dict):
            parse_ok, parsed = False, {}
    except Exception:
        parse_ok = False
    fn = known.get(got_name)
    schema_ok = bool(fn) and parse_ok and validate_json_schema(
        parsed, (fn or {}).get("parameters") or {})[0]
    single = len(calls) == 1
    name_ok = got_name == task["want_tool"]
    arg_acc = _arg_similarity(parsed, task["want_args"]) if parse_ok else 0.0
    args_ok = parse_ok and arg_acc >= 1.0
    valid_call = single and parse_ok and schema_ok and name_ok
    ok = valid_call and args_ok
    checks = {"call": True, "single": single, "parse": parse_ok,
              "schema": schema_ok, "name": name_ok, "args": args_ok}
    score = (0.1 + 0.1 * single + 0.1 * parse_ok + 0.2 * schema_ok
             + 0.3 * name_ok + 0.2 * arg_acc)
    detail = "tool=%s (ждали %s), args %.0f%%" % (
        got_name or "–", task["want_tool"], 100 * arg_acc)
    if not parse_ok:
        detail += "; arguments не JSON-объект"
    if not schema_ok:
        detail += "; schema FAIL"
    if not single:
        detail += "; вызовов %d" % len(calls)
    if not ok:
        LOG.fail("tools %s: %s" % (task["id"], detail))
    out = base_result(task, ok=ok, score=score, detail=detail, checks=checks,
                      valid_call=valid_call, arg_accuracy=arg_acc,
                      got_tool=got_name, got_args=parsed,
                      want_tool=task["want_tool"], want_args=task["want_args"], **common)
    out["transcript_file"] = _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "cat": "tools", "prompt": task["prompt"],
        "tools": tools, "response": r.get("content") or "", "tool_calls": calls,
        "got_tool": got_name, "got_args": parsed,
        "want_tool": task["want_tool"], "want_args": task["want_args"],
        "checks": checks, "arg_accuracy": arg_acc})
    return out


# ============================ Задания Go ============================
GO_HDR = ("Ты пишешь код на Go. Верни ТОЛЬКО исходный файл целиком, без пояснений и без "
          "обрамления backtick. Пакет: package skill. Только стандартная библиотека. "
          "Код должен компилироваться.\n")

GO_TASKS = [
    {"id": "go_hello", "cat": "go", "difficulty": "easy", "quick": True, "max_tokens": 400,
     "prompt": GO_HDR + textwrap.dedent("""\
         Реализуй func Five() int, которая возвращает число 5.
         Файл должен содержать только package skill и эту функцию."""),
     "tests": textwrap.dedent("""\
         package skill_test
         import (
         \t"testing"
         \tskill "skillbench"
         )
         func TestFive(t *testing.T) {
         \tif got := skill.Five(); got != 5 {
         \t\tt.Fatalf("Five() = %d, want 5", got)
         \t}
         }
         """)},
    {"id": "go_durations_simple", "cat": "go", "difficulty": "medium", "max_tokens": 1000,
     "prompt": GO_HDR + textwrap.dedent("""\
         Реализуй func SumSeconds(spec string) (int, error).
         spec — длительности Go через запятую, например "1h30m,45s". Пробелы игнорируются.
         Пустая строка даёт (0, nil). Возвращается сумма целых секунд."""),
     "tests": textwrap.dedent("""\
         package skill_test
         import (
         \t"testing"
         \tskill "skillbench"
         )
         func TestBasic(t *testing.T) {
         \tif v, e := skill.SumSeconds("1h30m,45s"); e != nil || v != 5445 { t.Fatalf("%d %v", v, e) }
         }
         func TestEmpty(t *testing.T) {
         \tif v, e := skill.SumSeconds(""); e != nil || v != 0 { t.Fatalf("%d %v", v, e) }
         }
         func TestSpaces(t *testing.T) {
         \tif v, e := skill.SumSeconds(" 1m , 30s "); e != nil || v != 90 { t.Fatalf("%d %v", v, e) }
         }
         """)},
    {"id": "go_topk", "cat": "go", "difficulty": "medium", "max_tokens": 1400,
     "prompt": GO_HDR + textwrap.dedent("""\
         Реализуй func TopK(counts map[string]int, k int) []string.
         Ключи по убыванию значения, при равных значениях — по возрастанию ключа.
         k <= 0 даёт пустой срез; k больше числа ключей — все ключи. Map менять нельзя."""),
     "tests": textwrap.dedent("""\
         package skill_test
         import (
         \t"reflect"
         \t"testing"
         \tskill "skillbench"
         )
         func TestOrder(t *testing.T) {
         \tgot := skill.TopK(map[string]int{"a":3,"b":5,"c":5,"d":1}, 3)
         \tif !reflect.DeepEqual(got, []string{"b","c","a"}) { t.Fatalf("%v", got) }
         }
         func TestZero(t *testing.T) {
         \tif len(skill.TopK(map[string]int{"a":1}, 0)) != 0 { t.Fatal("k=0") }
         }
         func TestOver(t *testing.T) {
         \tif !reflect.DeepEqual(skill.TopK(map[string]int{"z":1,"y":2}, 10), []string{"y","z"}) { t.Fatal("over") }
         }
         func TestNoMutate(t *testing.T) {
         \tm := map[string]int{"a":1,"b":2}; skill.TopK(m, 1)
         \tif len(m) != 2 || m["a"] != 1 { t.Fatal("mutated") }
         }
         """)},
    {"id": "go_fix_median", "cat": "go", "difficulty": "medium", "max_tokens": 1400,
     "prompt": GO_HDR + textwrap.dedent("""\
         Исправь функцию и верни файл целиком (package skill). Требования: пустой срез даёт 0;
         чётная длина — среднее двух центральных; входной срез изменяться НЕ должен.
         func Median(xs []int) float64 {
         \tif len(xs) == 0 { return 0 }
         \tsort.Ints(xs)
         \tn := len(xs)
         \tif n%2 == 1 { return float64(xs[n/2]) }
         \treturn float64(xs[n/2] + xs[n/2+1]) / 2
         }"""),
     "tests": textwrap.dedent("""\
         package skill_test
         import (
         \t"reflect"
         \t"testing"
         \tskill "skillbench"
         )
         func TestOdd(t *testing.T)  { if skill.Median([]int{5,1,3}) != 3 { t.Fatal("odd") } }
         func TestEven(t *testing.T) { if skill.Median([]int{4,1,3,2}) != 2.5 { t.Fatal("even") } }
         func TestEmpty(t *testing.T){ if skill.Median(nil) != 0 { t.Fatal("empty") } }
         func TestTwo(t *testing.T)  { if skill.Median([]int{10,2}) != 6 { t.Fatal("two") } }
         func TestNoMutate(t *testing.T) {
         \tin := []int{9,1,5}; skill.Median(in)
         \tif !reflect.DeepEqual(in, []int{9,1,5}) { t.Fatalf("%v", in) }
         }
         """)},
    {"id": "go_handler", "cat": "go", "difficulty": "hard", "max_tokens": 1800, "race": True,
     "prompt": GO_HDR + textwrap.dedent("""\
         Реализуй func NewCounterHandler() http.Handler.
         POST /inc увеличивает счётчик на 1 и отвечает 200; GET /count отдаёт JSON {"count":N};
         остальные пути и методы — 404. Счётчик начинается с 0 и безопасен при параллельных запросах."""),
     "tests": textwrap.dedent("""\
         package skill_test
         import (
         \t"encoding/json"
         \t"net/http"
         \t"net/http/httptest"
         \t"sync"
         \t"testing"
         \tskill "skillbench"
         )
         func do(h http.Handler, m, p string) *httptest.ResponseRecorder {
         \tw := httptest.NewRecorder(); h.ServeHTTP(w, httptest.NewRequest(m, p, nil)); return w
         }
         func count(t *testing.T, h http.Handler) int {
         \tvar v struct{ Count int `json:"count"` }
         \tif e := json.Unmarshal(do(h, "GET", "/count").Body.Bytes(), &v); e != nil { t.Fatal(e) }
         \treturn v.Count
         }
         func TestInc(t *testing.T) {
         \th := skill.NewCounterHandler()
         \tif w := do(h, "POST", "/inc"); w.Code != 200 { t.Fatalf("code %d", w.Code) }
         \tif c := count(t, h); c != 1 { t.Fatalf("count %d", c) }
         }
         func TestZero(t *testing.T) {
         \tif c := count(t, skill.NewCounterHandler()); c != 0 { t.Fatalf("%d", c) }
         }
         func Test404(t *testing.T) {
         \th := skill.NewCounterHandler()
         \tif do(h, "GET", "/inc").Code != 404 || do(h, "POST", "/x").Code != 404 { t.Fatal("404") }
         }
         func TestConcurrent(t *testing.T) {
         \th := skill.NewCounterHandler(); var wg sync.WaitGroup
         \tconst n = 300
         \tfor i := 0; i < n; i++ { wg.Add(1); go func(){ defer wg.Done(); do(h, "POST", "/inc") }() }
         \twg.Wait()
         \tif c := count(t, h); c != n { t.Fatalf("count %d, want %d", c, n) }
         }
         func TestConcurrentReadWrite(t *testing.T) {
         \th := skill.NewCounterHandler(); var wg sync.WaitGroup
         \tfor i := 0; i < 100; i++ { wg.Add(1); go func(){ defer wg.Done(); do(h, "POST", "/inc") }() }
         \tfor i := 0; i < 50; i++ { wg.Add(1); go func(){ defer wg.Done(); do(h, "GET", "/count") }() }
         \twg.Wait()
         \tif c := count(t, h); c != 100 { t.Fatalf("count %d", c) }
         }
         """)},
    {"id": "go_durations_full", "cat": "go", "difficulty": "hard", "max_tokens": 1600,
     "prompt": GO_HDR + textwrap.dedent("""\
         Реализуй func SumSeconds(spec string) (int, error).
         spec — длительности Go через запятую, например "1h30m,45s,2m"; пробелы игнорируются.
         Пустая строка даёт (0, nil). Возвращается сумма целых секунд (дробные отбрасываются).
         Любая некорректная длительность — ненулевая ошибка."""),
     "tests": textwrap.dedent("""\
         package skill_test
         import (
         \t"testing"
         \tskill "skillbench"
         )
         func TestBasic(t *testing.T) {
         \tif v, e := skill.SumSeconds("1h30m,45s,2m"); e != nil || v != 5565 { t.Fatalf("%d %v", v, e) }
         }
         func TestEmpty(t *testing.T) {
         \tif v, e := skill.SumSeconds(""); e != nil || v != 0 { t.Fatalf("%d %v", v, e) }
         }
         func TestSpaces(t *testing.T) {
         \tif v, e := skill.SumSeconds(" 1m , 30s "); e != nil || v != 90 { t.Fatalf("%d %v", v, e) }
         }
         func TestFraction(t *testing.T) {
         \tif v, e := skill.SumSeconds("1500ms,2s"); e != nil || v != 3 { t.Fatalf("%d %v", v, e) }
         }
         func TestBad(t *testing.T) { if _, e := skill.SumSeconds("1h,oops"); e == nil { t.Fatal("want err") } }
         """)},
]


def run_go_task(chat, task, cfg, workroot):
    if not go_bin():
        return base_result(task, status="skip", detail="go не найден в PATH")
    ws = Path(workroot) / task["id"]; t0 = time.time()
    try:
        r, meta = ask_code(chat, [{"role": "user", "content": task["prompt"]}],
                           task["max_tokens"], cfg)
    except ChatError as e:
        return infra_result(task, e)
    src = r.get("content") or ""
    common = {"elapsed": time.time() - t0, "response": src[:4000],
              "reasoning_chars": len(r["reasoning"]), "finish": r["finish"], "usage": r["usage"],
              "truncated": meta["truncated"], "retried_truncation": meta["retried_truncation"],
              "attempts": meta["attempts"], "token_budget": meta["budget"]}
    trunc_note = " [обрезано по max_tokens]" if meta["truncated"] else ""
    if not src.strip():
        detail = "пустой content"
        if r["reasoning"]:
            detail += ", reasoning %d симв. (ответ ушёл в thinking)" % len(r["reasoning"])
        return base_result(task, status="empty_content", detail=detail + trunc_note, **common)
    fmt_ok, fmt_diag = check_response_format(src)
    if not fmt_ok:
        LOG.fail("Ответ модели не похож на код Go: %s" % fmt_diag)
        return base_result(task, status="wrong_format", detail=fmt_diag + trunc_note, **common)
    code, extract_diag, emeta = extract_code_with_diag(src, expect_pkg="skill")
    if not code:
        LOG.fail("Не удалось извлечь код: %s" % extract_diag)
        return base_result(task, status="extract_fail", detail=extract_diag + trunc_note, **common)
    go_module(ws, {"solution.go": code + "\n", "hidden_test.go": task["tests"]})
    res = go_test(ws, cfg.gocache, race=task.get("race", False))
    detail = "%d/%d тестов" % (res["passed"], res["total"])
    if res["build_errors"]:
        detail += "; сборка: " + "; ".join(res["build_errors"])[:180]
        LOG.fail("Ошибки сборки: %s" % "; ".join(res["build_errors"])[:300])
    elif not res["total"]:
        detail += "; " + (res["stderr"][:180] or "нет результатов тестов")
    if res["timeout"]:
        detail += "; таймаут go test"
    if res["data_race"]:
        detail += "; DATA RACE"
    if res["race_note"]:
        detail += "; " + res["race_note"]
    if emeta.get("package") and emeta["package"] != "skill":
        detail += "; package %s вместо skill" % emeta["package"]
    detail += trunc_note
    if not res["ok"] and res["tests"]:
        failed = [k for k, v in res["tests"].items() if v == "fail"]
        LOG.fail("Проваленные тесты: %s" % ", ".join(failed))
    return base_result(task, ok=res["ok"],
                       score=(res["passed"] / res["total"]) if res["total"] else 0.0,
                       detail=detail, checks=res["tests"], code=code[:8000],
                       extract_diag=extract_diag, race=res["race"], data_race=res["data_race"],
                       compiled=bool(res["total"]), **common)


# ============================ Песочница и агент ============================
class SandboxError(Exception):
    pass


class Sandbox:
    VERBS = {"test", "build", "vet", "fmt", "run", "list"}
    BAD = ("-exec", "-toolexec", "-modfile", "-overlay", "-gcflags", "-ldflags")

    def __init__(self, root, cache, allow_go=True, max_out=6000, max_write=200000,
                 allow_sh=False, shim=None):
        self.root = Path(root).resolve(); self.cache = Path(cache)
        self.allow_go = allow_go and bool(go_bin())
        self.max_out, self.max_write, self.calls = max_out, max_write, []
        self.allow_sh = bool(allow_sh and shim)
        self.shim = str(shim) if shim else None
        self.sh_cmds = []
        self.go_args = []

    def _path(self, rel):
        rel = (rel or ".").strip()
        if rel.startswith("/") or ".." in Path(rel).parts:
            raise SandboxError("путь вне песочницы: %s" % rel)
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise SandboxError("путь вне песочницы: %s" % rel)
        return p

    def _clip(self, s):
        s = s if isinstance(s, str) else str(s)
        return s if len(s) <= self.max_out else s[:self.max_out] + "\n...[обрезано]"

    def list_dir(self, path="."):
        p = self._path(path)
        if not p.is_dir():
            raise SandboxError("не каталог: %s" % path)
        items = ["%s%s" % (c.name, "/" if c.is_dir() else " (%d B)" % c.stat().st_size)
                 for c in sorted(p.iterdir()) if not c.name.startswith(".")]
        return self._clip("\n".join(items) or "(пусто)")

    def read_file(self, path):
        p = self._path(path)
        if not p.is_file():
            raise SandboxError("нет файла: %s" % path)
        return self._clip(p.read_text(encoding="utf-8", errors="replace"))

    def write_file(self, path, content):
        if not isinstance(content, str):
            raise SandboxError("content должен быть строкой")
        if len(content) > self.max_write:
            raise SandboxError("слишком большой файл")
        p = self._path(path); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return "записано %d байт в %s" % (len(content.encode()), path)

    def run_go(self, args):
        if not self.allow_go:
            raise SandboxError("go недоступен в этом задании")
        if isinstance(args, str):
            args = shlex.split(args)
        if not isinstance(args, list) or not args:
            raise SandboxError("args — непустой массив")
        args = [str(a) for a in args]
        if args[0] not in self.VERBS:
            raise SandboxError("разрешены только go %s" % "|".join(sorted(self.VERBS)))
        if any(a.split("=")[0] in self.BAD for a in args):
            raise SandboxError("запрещённый флаг")
        argv = [go_bin()] + args
        if args[0] == "test" and "-count=1" not in args:
            argv += ["-count=1"]
        r = run_cmd(argv, cwd=self.root, timeout=120, extra_env=go_env(self.root, self.cache))
        return self._clip("rc=%d\n%s" % (r["rc"], (r["out"] + "\n" + r["err"]).strip()[-4000:]))

    def run_sh(self, command):
        if not self.allow_sh:
            raise SandboxError("run_sh недоступен в этом задании")
        if not isinstance(command, str) or not command.strip():
            raise SandboxError("command — непустая строка")
        self.sh_cmds.append(command)
        extra = go_env(self.root, self.cache) if self.allow_go else None
        r = safe_sh(command, self.root, self.shim, timeout=120, extra_env=extra,
                    fsize_mb=64, cpu_s=60)
        if r["rejected"]:
            raise SandboxError("команда отклонена песочницей: %s" % r["rejected"])
        return self._clip("rc=%d\n%s" % (
            r["rc"], ((r["out"] or "") + "\n" + (r["err"] or "")).strip()[-4000:]))

    def go_verb_calls(self, verb):
        return sum(1 for a in self.go_args if a and str(a[0]) == verb)

    def exec_tool(self, name, args):
        self.calls.append(name)
        try:
            if name == "list_dir":
                return {"ok": True, "result": self.list_dir(args.get("path", "."))}
            if name == "read_file":
                return {"ok": True, "result": self.read_file(args.get("path", ""))}
            if name == "write_file":
                return {"ok": True, "result": self.write_file(args.get("path", ""),
                                                              args.get("content", ""))}
            if name == "run_go":
                a = args.get("args", [])
                if isinstance(a, str):
                    try:
                        a = shlex.split(a)
                    except ValueError:
                        a = []
                self.go_args.append(list(a) if isinstance(a, list) else [])
                return {"ok": True, "result": self.run_go(a)}
            if name == "run_sh":
                return {"ok": True, "result": self.run_sh(args.get("command", ""))}
            return {"ok": False, "error": "неизвестный инструмент: %s" % name}
        except SandboxError as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:
            return {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}


def _fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props, "required": req}}}


TOOLS_SCHEMA = [
    _fn("list_dir", "Список файлов каталога песочницы", {"path": {"type": "string"}}, []),
    _fn("read_file", "Прочитать файл песочницы", {"path": {"type": "string"}}, ["path"]),
    _fn("write_file", "Записать файл целиком",
        {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"]),
    _fn("run_go", "Запустить go: test|build|vet|fmt|run|list",
        {"args": {"type": "array", "items": {"type": "string"}}}, ["args"]),
]
TOOLS_SCHEMA_STEP = TOOLS_SCHEMA + [
    _fn("run_sh", "Выполнить shell-команду в песочнице (sh -c): test, wc, grep, go …",
        {"command": {"type": "string"}}, ["command"]),
]

AGENT_SYSTEM = ("Ты автономный инженер. Работай инструментами в песочнице: осмотри файлы, внеси "
                "правки, проверь результат. Не выдумывай содержимое файлов — читай их. "
                "Когда задача выполнена, ответь текстом DONE без вызовов инструментов.")
JSON_PROTOCOL = ('\nИнструменты вызывай СТРОГО одним JSON-объектом на сообщение, без пояснений '
                 'и без backtick:\n{"tool": "read_file", "args": {"path": "clamp.go"}}\n'
                 'Доступны: list_dir{path}, read_file{path}, write_file{path,content}, run_go{args:[...]}.\n'
                 'Когда всё готово: {"tool": "finish", "args": {}}')

def _json_escape_ctrl(text):
    """Экранирует сырые управляющие символы ВНУТРИ строковых литералов JSON.
    Модели регулярно пишут многострочный content в write_file без \\n:
    границы объекта и кавычки корректны, но строгий json.loads отвергает
    такой текст. Вне строк ничего не меняется — форматирование сохраняется."""
    out, instr, esc = [], False, False
    for ch in text:
        if instr:
            if esc:
                out.append(ch); esc = False; continue
            if ch == "\\":
                out.append(ch); esc = True; continue
            if ch == '"':
                out.append(ch); instr = False; continue
            if ch == "\n":
                out.append("\\n"); continue
            if ch == "\r":
                out.append("\\r"); continue
            if ch == "\t":
                out.append("\\t"); continue
            if ord(ch) < 0x20:
                out.append("\\u%04x" % ord(ch)); continue
            out.append(ch); continue
        if ch == '"':
            instr = True
        out.append(ch)
    return "".join(out)


def _json_loads_lenient(s):
    """Строгий разбор первым; ремонт — только если строгий отказал.
    Валидный JSON никогда не переписывается. None = разобрать не удалось.
    Применяется ТОЛЬКО на пути исполнения агента, не в грейдерах и не в
    parse_plan (там строгость — измеряемое свойство / контракт Go)."""
    s = s or ""
    try:
        return json.loads(s)
    except Exception:
        pass
    try:
        return json.loads(_json_escape_ctrl(s))
    except Exception:
        return None



def _json_objects(text):
    res, i, n = [], 0, len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth, instr, esc, j = 0, False, False, i
        while j < n:
            c = text[j]
            if instr:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    instr = False
            else:
                if c == '"':
                    instr = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        obj = _json_loads_lenient(text[i:j + 1])
                        if isinstance(obj, dict):
                            res.append(obj)
                        break
            j += 1
        i = j + 1
    return res


def _json_action(text):
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?[ \t]*\n?", "", t)
    t = re.sub(r"\n?```[ \t]*$", "", t).strip()
    for d in _json_objects(t):
        if isinstance(d, dict) and isinstance(d.get("tool"), str):
            return {"tool": d["tool"], "args": d.get("args") or {}}
    return None


def _est_tokens(msgs):
    n = 0
    for m in msgs:
        n += len(m.get("content") or "")
        for tc in m.get("tool_calls") or []:
            n += len(json.dumps(tc, ensure_ascii=False))
    return n // 3 + 8 * len(msgs)


def prune_messages(msgs, keep_last=6):
    if len(msgs) <= 2 + keep_last:
        return 0
    changed = 0
    for m in msgs[2:-keep_last]:
        c = m.get("content") or ""
        role = m.get("role")
        if role in ("tool", "user") and len(c) > 220:
            m["content"] = json.dumps({"ok": True, "result": "[свёрнуто %d симв]" % len(c)},
                                      ensure_ascii=False)
            changed += 1
        elif role == "assistant" and not m.get("tool_calls") and len(c) > 220:
            m["content"] = c[:120] + " …[свёрнуто]"
            changed += 1
    return changed


CALL_FIELD_CAP = 2048


def _trunc_field(v):
    """Поле для calls_detail (ISSUES #1): ~2 КБ; длинные значения сохраняют
    голову И хвост — у run_go важен и rc, и итог stdout/тестов."""
    s = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
    if len(s) <= CALL_FIELD_CAP:
        return s
    return s[:1400] + "…[%d симв.]…" % len(s) + s[-500:]


def run_agent(chat, task, sb, cfg, system=None, user=None, tools=None,
              protocol=None, listing=True, finish_on_text=False):
    base_user = user if user is not None else task["prompt"]
    user = base_user + ("\nФайлы в песочнице:\n" + sb.list_dir(".") if listing else "")
    sys_text = system if system is not None else AGENT_SYSTEM
    tools_schema = tools if tools is not None else TOOLS_SCHEMA
    json_protocol = protocol if protocol is not None else JSON_PROTOCOL
    msgs = [{"role": "system", "content": sys_text}, {"role": "user", "content": user}]
    steps = invalid = switches = total_pruned = 0
    finished = False; proto = "tools"; use_tools = True
    transcript = []; t0 = time.time(); infra = None; trunc_steps = 0
    final_text = ""
    ctx = int(getattr(cfg, "ctx_tokens", 0) or 0)

    def ctx_control(last_usage):
        nonlocal total_pruned
        if not ctx:
            return
        est = _est_tokens(msgs)
        u = last_usage or {}
        if u.get("prompt_tokens"):
            est = max(est, int(u["prompt_tokens"]) + int(u.get("completion_tokens") or 0))
        if est > ctx * 0.72:
            p = prune_messages(msgs)
            if p:
                total_pruned += p
                transcript.append({"step": steps, "pruned": p})
            est = _est_tokens(msgs)
            room = max(ctx - est, 256)
            sb.max_out = int(min(6000, max(600, room * 3 * 0.6)))

    while steps < cfg.max_steps and time.time() - t0 < cfg.agent_timeout:
        steps += 1
        try:
            r = chat_ask(chat, msgs, cfg.agent_max_tokens, cfg,
                         tools=tools_schema if use_tools else None)
        except ChatError as e:
            infra = str(e)[:200]
            transcript.append({"step": steps, "error": infra})
            break
        if r.get("finish") == "length":
            trunc_steps += 1
        if (r.get("content") or "").strip():
            final_text = r["content"]
        entry = {"step": steps, "content": r["content"][:1200],
                 "finish": r.get("finish", ""),
                 "calls": [(tc.get("function") or {}).get("name")
                           for tc in r["tool_calls"]]}
        transcript.append(entry)
        if use_tools and r["tool_calls"]:
            msgs.append({"role": "assistant", "content": r["content"] or "",
                         "tool_calls": r["tool_calls"]})
            details = []
            for tc in r["tool_calls"]:
                f = tc.get("function") or {}
                a = _json_loads_lenient(f.get("arguments") or "{}")
                if not isinstance(a, dict):
                    a = {}; invalid += 1
                name = f.get("name") or ""
                if name.lower() in ("finish", "done", "submit", "complete"):
                    finished = True
                    res = {"ok": True, "result": "задача завершена"}
                else:
                    res = sb.exec_tool(name, a if isinstance(a, dict) else {})
                if not res["ok"]:
                    invalid += 1
                # ISSUES #1: фиксируем аргументы и результаты — цепочка
                # «генерация → преобразование» должна быть видна в транскрипте.
                details.append({"name": name, "args": _trunc_field(a),
                                "result": _trunc_field(res)})
                msgs.append({"role": "tool", "tool_call_id": tc.get("id") or f.get("name") or "call",
                             "content": json.dumps(res, ensure_ascii=False)})
            if details:
                entry["calls_detail"] = details
            ctx_control(r.get("usage"))
            if finished:
                break
            continue
        if finish_on_text and (r.get("content") or "").strip() and _json_action(r["content"]) is None:
            finished = True
            transcript.append({"step": steps, "finish": "text"})
            break
        if use_tools and steps == 1:
            proto = "json"; use_tools = False; switches += 1
            transcript.append({"step": steps, "protocol_switch": "json"})
            msgs = [{"role": "system", "content": sys_text + json_protocol},
                    {"role": "user", "content": user}]
            continue
        act = _json_action(r["content"])
        if act is None:
            if re.search(r"\bDONE\b|готово|задача выполнена", r["content"], re.I):
                finished = True; break
            invalid += 1
            msgs += [{"role": "assistant", "content": r["content"] or ""},
                     {"role": "user", "content": "Не понял действие. Ответь одним JSON-объектом с полем tool."}]
            ctx_control(r.get("usage"))
            continue
        if act["tool"] == "finish":
            finished = True; break
        res = sb.exec_tool(act["tool"], act["args"] if isinstance(act["args"], dict) else {})
        if not res["ok"]:
            invalid += 1
        # ISSUES #1: то же звено «генерация → преобразование» для JSON-протокола.
        entry["calls_detail"] = [{"name": act["tool"],
                                  "args": _trunc_field(act["args"] if isinstance(act["args"], dict) else {}),
                                  "result": _trunc_field(res)}]
        msgs += [{"role": "assistant", "content": r["content"] or ""},
                 {"role": "user", "content": json.dumps(res, ensure_ascii=False)}]
        ctx_control(r.get("usage"))
    return {"steps": steps, "invalid": invalid, "finished": finished, "protocol": proto,
            "protocol_switches": switches, "tool_calls": len(sb.calls), "transcript": transcript,
            "infra": infra, "truncated_steps": trunc_steps, "pruned": total_pruned,
            "final_text": final_text}


def _setup_clamp(ws):
    go_module(ws, {
        "clamp.go": 'package skill\n'
                    '// Clamp ограничивает v диапазоном [lo, hi].\n'
                    'func Clamp(v, lo, hi int) int {\n'
                    '\tif v < lo {\n\t\treturn hi\n\t}\n'
                    '\tif v > hi {\n\t\treturn lo\n\t}\n'
                    '\treturn v\n}\n',
        "clamp_test.go": 'package skill\nimport "testing"\n'
                         'func TestInside(t *testing.T) {\n'
                         '\tif Clamp(5, 0, 10) != 5 {\n\t\tt.Fatal("inside")\n\t}\n}\n'})


CLAMP_HIDDEN = textwrap.dedent("""\
    package skill_test
    import (
    \t"testing"
    \tskill "skillbench"
    )
    func TestInside(t *testing.T) { if skill.Clamp(5, 0, 10) != 5 { t.Fatal("inside") } }
    func TestBelow(t *testing.T)  { if skill.Clamp(-3, 0, 10) != 0 { t.Fatal("below") } }
    func TestAbove(t *testing.T)  { if skill.Clamp(42, 0, 10) != 10 { t.Fatal("above") } }
    func TestEdges(t *testing.T)  { if skill.Clamp(0,0,10) != 0 || skill.Clamp(10,0,10) != 10 { t.Fatal("edges") } }
    func TestNeg(t *testing.T)    { if skill.Clamp(-5, -10, -1) != -5 { t.Fatal("neg") } }
    """)


def _setup_rename(ws):
    go_module(ws, {
        "api.go": 'package skill\nfunc OldName(xs []int) int {\n'
                  '\ts := 0\n\tfor _, x := range xs {\n\t\ts += x\n\t}\n\treturn s\n}\n',
        "caller.go": 'package skill\nfunc Total(xs []int) int {\n\treturn OldName(xs) * 2\n}\n'})


RENAME_HIDDEN = textwrap.dedent("""\
    package skill_test
    import (
    \t"testing"
    \tskill "skillbench"
    )
    func TestNewName(t *testing.T) { if skill.NewName([]int{1,2,3}) != 6 { t.Fatal("sum") } }
    func TestCaller(t *testing.T)  { if skill.Total([]int{1,2,3}) != 12 { t.Fatal("total") } }
    func TestEmpty(t *testing.T)   { if skill.NewName(nil) != 0 { t.Fatal("empty") } }
    """)

REPORT_DATA = [
    {"host": "alpha", "status": 200, "bytes": 1200}, {"host": "bravo", "status": 503, "bytes": 300},
    {"host": "alpha", "status": 500, "bytes": 800},  {"host": "charlie", "status": 200, "bytes": 1500},
    {"host": "bravo", "status": 200, "bytes": 900},  {"host": "alpha", "status": 200, "bytes": 1000},
    {"host": "charlie", "status": 502, "bytes": 100},
]


def _setup_report(ws):
    p = Path(ws); p.mkdir(parents=True, exist_ok=True)
    (p / "data.json").write_text(json.dumps(REPORT_DATA, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    (p / "README.md").write_text("Запись: host, status (HTTP-код), bytes.\nОшибка — status >= 500. "
                                 "Топ-хост — по сумме bytes.\n", encoding="utf-8")


def _setup_fix_test(ws):
    go_module(ws, {
        "sum.go": 'package skill\n'
                  '// Sum возвращает сумму элементов среза.\n'
                  'func Sum(xs []int) int {\n'
                  '\ttotal := 0\n'
                  '\tfor i := 1; i < len(xs); i++ { total += xs[i] }\n'
                  '\treturn total\n'
                  '}\n',
        "sum_test.go": 'package skill\n'
                       'import "testing"\n'
                       'func TestSumVisible(t *testing.T) {\n'
                       '\tif got := Sum([]int{1, 2, 3}); got != 6 {\n'
                       '\t\tt.Fatalf("Sum([1 2 3]) = %d, want 6", got)\n'
                       '\t}\n'
                       '}\n',
    })


FIX_TEST_HIDDEN = textwrap.dedent("""\
    package skill_test
    import (
    \t"math/rand"
    \t"testing"
    \tskill "skillbench"
    )
    func TestSumHidden(t *testing.T) {
    \tcases := []struct{ in []int; want int }{
    \t\t{nil, 0}, {[]int{1}, 1}, {[]int{1,2,3}, 6}, {[]int{-1,1}, 0}, {[]int{10,20,30}, 60},
    \t}
    \tfor _, c := range cases {
    \t\tif got := skill.Sum(c.in); got != c.want { t.Fatalf("Sum(%v)=%d want %d", c.in, got, c.want) }
    \t}
    }
    func TestSumProperty(t *testing.T) {
    \trnd := rand.New(rand.NewSource(42))
    \tfor iter := 0; iter < 60; iter++ {
    \t\txs := make([]int, rnd.Intn(20))
    \t\twant := 0
    \t\tfor i := range xs { xs[i] = rnd.Intn(2001) - 1000; want += xs[i] }
    \t\tif got := skill.Sum(xs); got != want { t.Fatalf("iter=%d Sum(%v)=%d want %d", iter, xs, got, want) }
    \t}
    }
    """)

REPORT_TIE_DATA = [
    {"host": "alpha",   "status": 200, "bytes": 1000},
    {"host": "bravo",   "status": 200, "bytes": 1000},
    {"host": "charlie", "status": 500, "bytes": 500},
]


def _setup_report_tie(ws):
    p = Path(ws); p.mkdir(parents=True, exist_ok=True)
    (p / "data.json").write_text(json.dumps(REPORT_TIE_DATA, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    (p / "README.md").write_text(
        "Запись: host, status (HTTP-код), bytes.\nОшибка — status >= 500.\n"
        "Топ-хост — по сумме bytes; при равенстве — лексикографически меньший host.\n",
        encoding="utf-8")


AGENT_TASKS = [
    {"id": "agent_fix_go", "cat": "agent", "difficulty": "medium", "quick": True,
     "setup": _setup_clamp, "go": True,
     "prompt": ("В песочнице Go-модуль. Функция Clamp в clamp.go неверна: должно быть lo при v < lo "
                "и hi при v > hi, иначе v. Исправь файл и добейся, чтобы go test проходил. "
                "Проверь себя через run_go.")},
    {"id": "agent_rename", "cat": "agent", "difficulty": "medium", "setup": _setup_rename, "go": True,
     "prompt": ("В песочнице Go-модуль. Переименуй OldName в NewName во ВСЕХ файлах, сохранив поведение. "
                "Проверь сборку (run_go build) и что обращений к OldName не осталось.")},
    {"id": "agent_report", "cat": "agent", "difficulty": "medium", "setup": _setup_report, "go": False,
     "prompt": ("В песочнице data.json — записи {host,status,bytes} и README.md с правилами. Посчитай: "
                "total_bytes — сумма bytes ВСЕХ записей (включая ошибки); n_errors — число записей со "
                "status >= 500; top_host — хост с наибольшей суммой bytes по ВСЕМ его записям "
                "(при равенстве — лексикографически меньший). Запиши answer.json "
                "ровно с ключами total_bytes, n_errors, top_host. Запуск кода недоступен — считай сам.")},
    {"id": "agent_fix_test", "cat": "agent", "difficulty": "medium",
     "setup": _setup_fix_test, "go": True,
     "prompt": ("В песочнице Go-модуль: sum.go и sum_test.go. Тест TestSumVisible падает. "
                "Сначала запусти run_go test и посмотри вывод. Найди и исправь баг в sum.go "
                "(тесты менять нельзя), добейся зелёных тестов и финально снова запусти "
                "run_go test.")},
    {"id": "agent_report_tie", "cat": "agent", "difficulty": "medium",
     "setup": _setup_report_tie, "go": False,
     "prompt": ("В песочнице data.json и README.md. Посчитай total_bytes, n_errors, top_host "
                "по правилам README и запиши answer.json ровно с этими тремя ключами. "
                "В данных есть ничья по bytes — примени правило разрешения ничьей из README. "
                "Запуск кода недоступен — считай сам.")},
]


def _purge_tests(root):
    root = Path(root)
    for p in root.rglob("*_test.go"):
        rel = p.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        try:
            p.unlink()
        except Exception:
            pass


def grade_agent(task, sb):
    tid = task["id"]
    if tid in ("agent_fix_go", "agent_rename"):
        _purge_tests(sb.root)
        hidden = CLAMP_HIDDEN if tid == "agent_fix_go" else RENAME_HIDDEN
        (sb.root / "hidden_test.go").write_text(hidden, encoding="utf-8")
        r = go_test(sb.root, sb.cache)
        detail = "%d/%d тестов; %s" % (r["passed"], r["total"],
                                       "; ".join(r["build_errors"])[:160] or
                                       r["stderr"][:160] or "сборка ок")
        return {"ok": r["ok"], "score": (r["passed"] / r["total"]) if r["total"] else 0.0,
                "detail": detail, "checks": r["tests"]}
    if tid == "agent_fix_test":
        _purge_tests(sb.root)
        (sb.root / "hidden_test.go").write_text(FIX_TEST_HIDDEN, encoding="utf-8")
        r = go_test(sb.root, sb.cache)
        ntest = sb.go_verb_calls("test")
        base = (r["passed"] / r["total"]) if r["total"] else 0.0
        checks = dict(r["tests"]); checks["ran_go_test"] = ntest >= 1
        detail = "%d/%d тестов; run_go test вызовов: %d" % (r["passed"], r["total"], ntest)
        if r["build_errors"]:
            detail += "; " + "; ".join(r["build_errors"])[:140]
        return {"ok": bool(r["ok"] and ntest >= 1),
                "score": 0.8 * base + (0.2 if ntest else 0.0),
                "detail": detail, "checks": checks}
    if tid in ("agent_report", "agent_report_tie"):
        data = REPORT_DATA if tid == "agent_report" else REPORT_TIE_DATA
        sums = {}
        for rec in data:
            sums[rec["host"]] = sums.get(rec["host"], 0) + rec["bytes"]
        want = {"total_bytes": sum(x["bytes"] for x in data),
                "n_errors": sum(1 for x in data if x["status"] >= 500),
                "top_host": sorted(sums.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]}
        try:
            got = json.loads((sb.root / "answer.json").read_text(encoding="utf-8"))
        except Exception as e:
            return {"ok": False, "score": 0.0, "detail": "answer.json не читается: %s" % e,
                    "checks": {}}
        ch = {k: got.get(k) == v for k, v in want.items()}
        return {"ok": all(ch.values()), "score": sum(ch.values()) / len(ch),
                "detail": "ждали %s, получили %s" % (want, {k: got.get(k) for k in want}),
                "checks": ch}
    return {"ok": False, "score": 0.0, "detail": "нет грейдера для %s" % tid, "checks": {}}


# ============================ Раннеры и транскрипты ============================
def base_result(task, **kw):
    d = {"id": task["id"], "cat": task["cat"], "difficulty": task.get("difficulty", "medium"),
         "status": "ok", "ok": False, "score": 0.0, "detail": ""}
    d.update(kw)
    return d


def infra_result(task, detail):
    return base_result(task, status="infra_error", detail=str(detail)[:200], response="")


def _transcript_files(root, cap=4000, max_files=200):
    """Снапшот файлов песочницы для транскрипта (ISSUES #3).
    Строго в пределах workspace: relpath от root, без '..'; симлинк — только
    если цель внутри ws, иначе пропуск; системные каталоги go-телеметрии
    (Library/) в артефакты не попадают."""
    out = {}
    root = Path(root)
    try:
        root_res = root.resolve()
    except OSError:
        return out
    try:
        paths = sorted(p for p in root.rglob("*") if p.is_file())
    except OSError:
        return out
    for p in paths[:max_files]:
        try:
            rel = p.relative_to(root)
            if any(part.startswith(".") for part in rel.parts):
                continue
            if "Library" in rel.parts:  # go-телеметрия и системный мусор macOS
                continue
            if p.is_symlink():
                try:
                    p.resolve().relative_to(root_res)
                except (ValueError, OSError):
                    continue  # цель вне песочницы — пропускаем
                # ключ остаётся rel-путём самой ссылки, не цели
            data = p.read_bytes()[:cap]
            if b"\0" in data[:512]:
                continue
            out[str(rel)] = data.decode("utf-8", "replace")
        except OSError:
            continue
    return out


def _save_transcript(cfg, workroot, task_id, payload):
    """Атомарная запись транскрипта; сбой журналирования не роняет результат."""
    try:
        out = Path(cfg.results_dir) / "transcripts"
        out.mkdir(parents=True, exist_ok=True)
        try:
            rel = Path(workroot).resolve().relative_to(Path(cfg.workroot).resolve())
            prefix = "_".join(rel.parts)
        except Exception:
            prefix = Path(workroot).name
        name = ("%s_%s" % (prefix, task_id)) if prefix else task_id
        name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
        p = out / ("%s.json" % name)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                       encoding="utf-8")
        os.replace(tmp, p)
        return str(p)
    except Exception as e:
        LOG.warn("транскрипт %s не сохранён: %s: %s" % (task_id, type(e).__name__, e))
        return None


def run_agent_task(chat, task, cfg, workroot):
    ws = Path(workroot) / task["id"]; ws.mkdir(parents=True, exist_ok=True); task["setup"](ws)
    if task.get("go") and not go_bin():
        return base_result(task, status="skip", detail="go не найден в PATH")
    sb = Sandbox(ws, cfg.gocache, allow_go=task.get("go", False)); t0 = time.time()
    run = run_agent(chat, task, sb, cfg)
    _save_transcript(cfg, workroot, task["id"], {
        "task": task["id"], "steps": run["steps"], "protocol": run["protocol"],
        "transcript": run["transcript"], "tool_calls": sb.calls,
        "final_files": _transcript_files(sb.root)})
    if run.get("infra"):
        return base_result(task, status="infra_error", detail=run["infra"],
                           steps=run["steps"], tool_calls=run["tool_calls"],
                           transcript=run["transcript"], elapsed=time.time() - t0)
    g = grade_agent(task, sb)
    if not g["ok"]:
        LOG.fail("Агент не справился: %s" % g["detail"])
    detail = g["detail"]
    if run.get("truncated_steps"):
        detail += " [обрезано шагов: %d]" % run["truncated_steps"]
    if run.get("pruned"):
        detail += " [свёрнуто сообщений: %d]" % run["pruned"]
    return base_result(task, ok=g["ok"], score=g["score"], detail=detail, checks=g["checks"],
                       steps=run["steps"], invalid_calls=run["invalid"], protocol=run["protocol"],
                       protocol_switches=run.get("protocol_switches", 0),
                       tool_calls=run["tool_calls"], finished=run["finished"],
                       truncated_steps=run["truncated_steps"], pruned=run.get("pruned", 0),
                       elapsed=time.time() - t0, transcript=run["transcript"])


RUNNERS = {"go": run_go_task, "html": run_html_task, "agent": run_agent_task,
           "needle": run_needle_task, "struct": run_struct_task, "tools": run_tools_task,
           "plan": run_plan_task, "verify": run_verify_task, "step": run_step_task,
           "ru": run_ru_task}


def all_tasks():
    return (GO_TASKS + HTML_TASKS + AGENT_TASKS + NEEDLE_TASKS + STRUCT_TASKS +
            TOOLS_FC_TASKS + PLAN_TASKS + VERIFY_TASKS + STEP_TASKS + RU_TASKS)


# ============================ Профили llama-runner: отбор и скоринг ============================
# Карта «профиль → релевантные категории/задачи + веса». Основана на description
# профилей конфигурации llama-runner: root — смешанные задачи (не код и не проза),
# auto — планирование, coder — код (Go и HTML), deep — длинный контекст и
# кросс-файловые изменения, author — проза.
PROFILE_SPECS = {
    "root": {
        "title": "универсальные смешанные задачи (не код и не проза)",
        "weights": {"struct": 1.0, "tools": 1.0, "agent": 0.8, "needle": 0.6, "step": 0.6},
        "tasks": {"agent": ["agent_report", "agent_report_tie"],
                  "step": ["step_no_clarify", "step_summary_shape"]},
    },
    "auto": {
        "title": "планировщик: JSON-план, DAG, verify-команды",
        "weights": {"plan": 1.0, "verify": 0.9, "struct": 0.7, "needle": 0.3},
        "tasks": {},
    },
    "coder": {
        "title": "исполнитель кода: Go и HTML, TDD, отладка, тесты",
        "weights": {"go": 1.0, "html": 0.8, "agent": 1.0, "step": 0.9, "tools": 0.5},
        "tasks": {"agent": ["agent_fix_go", "agent_rename", "agent_fix_test"],
                  "step": ["step_prior_tests", "step_retry_fix"]},
    },
    "deep": {
        "title": "глубокий анализ: длинный контекст, кросс-файловые изменения, ревью",
        "weights": {"needle": 1.0, "agent": 0.9, "go": 0.8},
        "tasks": {"go": ["go_handler", "go_durations_full"],
                  "agent": ["agent_rename", "agent_report", "agent_report_tie"]},
    },
    "author": {
        "title": "проза: README, отчёты, статьи; длинный контекст",
        "weights": {"ru": 1.0, "needle": 0.7, "step": 0.6},
        "tasks": {"step": ["step_prose_artifact", "step_summary_shape"]},
    },
}


def task_in_spec(task, spec):
    if task["cat"] not in spec["weights"]:
        return False
    ids = (spec.get("tasks") or {}).get(task["cat"])
    return ids is None or task["id"] in ids


def select_profile_tasks(spec, quick=False):
    ts = [t for t in all_tasks() if task_in_spec(t, spec)]
    if quick:
        ts = [t for t in ts if t.get("quick")]
    return ts


def select_tasks(cfg):
    if cfg.profile:
        ts = select_profile_tasks(PROFILE_SPECS[cfg.profile], cfg.quick)
    else:
        ts = all_tasks()
    if cfg.quick:
        ts = [t for t in ts if t.get("quick")]
    # ISSUES #5: реальный механизм сужения прогона (вместо фантомного --only).
    ids = set(getattr(cfg, "task_ids", None) or [])
    cats = set(getattr(cfg, "task_cats", None) or [])
    if ids or cats:
        ts = [t for t in ts if t["id"] in ids or t["cat"] in cats]
    return ts


def profile_score(results, spec):
    """Взвешенный счёт профиля по результатам прогонов + покрытие.
    score = Σ w_c·cat_c / Σ w_c по категориям с данными; покрытие — доля
    исполненных задач из полного набора профиля (quick-прогон покрытие снижает)."""
    selected = [t for t in all_tasks() if task_in_spec(t, spec)]
    sel_ids = {t["id"] for t in selected}
    rs = [r for r in results if r.get("id") in sel_ids]
    executed = [r for r in rs if r["status"] not in EXCLUDED_STATUSES]
    cats, num_, den = {}, 0.0, 0.0
    for c, w in spec["weights"].items():
        v = cat_score(executed, c)
        cats[c] = v
        if v is not None:
            num_ += w * v; den += w
    return {"score": (num_ / den) if den else None,
            "cats": cats,
            "n": len(executed), "total": len(selected),
            "coverage": (len(executed) / len(selected)) if selected else 0.0}


def rank_models(rows, spec):
    """Ранжирование под профиль: счёт ↓, при равенстве tg t/s ↓, затем имя."""
    scored = []
    for r in rows:
        if r.get("error"):
            continue
        ps = profile_score(r.get("tasks") or [], spec)
        if ps["score"] is None:
            continue
        scored.append((r, ps))
    scored.sort(key=lambda x: (-(x[1]["score"]),
                               -((x[0].get("speed") or {}).get("tg") or 0.0),
                               x[0]["name"]))
    return scored


def build_recommendation(profile, ranked, merged_profile, config_path):
    """Итог подбора: лучшая модель + фрагмент конфига для вставки."""
    if not ranked:
        return {"profile": profile, "config": str(config_path), "chosen": None,
                "reason": "нет моделей с измеренным счётом профиля"}
    row, ps = ranked[0]
    target = "root" if profile == "root" else "profiles.%s" % profile
    needle_ok = [t.get("actual_tokens") or 0 for t in row.get("tasks") or []
                 if t.get("cat") == "needle" and t.get("ok")
                 and t.get("status") not in EXCLUDED_STATUSES]
    verified = max(needle_ok) if needle_ok else 0
    try:
        claim = int(str((merged_profile or {}).get("c", "0")))
    except ValueError:
        claim = 0
    return {"profile": profile, "config": str(config_path),
            "chosen": {"name": row["name"], "path": row["path"],
                       "score": ps["score"], "coverage": ps["coverage"],
                       "cats": ps["cats"],
                       "pp_ts": (row.get("speed") or {}).get("pp"),
                       "tg_ts": (row.get("speed") or {}).get("tg"),
                       "ctx_verified": verified, "ctx_profile": claim},
            "suggested": {"target": target, "model": row["path"]},
            "ranking": [{"name": r["name"], "path": r["path"], "score": p["score"],
                         "coverage": p["coverage"],
                         "tg_ts": (r.get("speed") or {}).get("tg")}
                        for r, p in ranked]}


# ============================ Агрегаты ============================
def cat_score(rs, cat):
    v = [r["score"] for r in rs if r["cat"] == cat and r["status"] not in EXCLUDED_STATUSES]
    return sum(v) / len(v) if v else None


def total_checks(rs):
    total = passed = 0
    for r in rs:
        if r["status"] in EXCLUDED_STATUSES:
            continue
        checks = r.get("checks", {})
        if checks:
            total += len(checks)
            passed += sum(1 for v in checks.values() if v)
        else:
            total += 1
            passed += 1 if r["ok"] else 0
    return passed, total


def infra_count(rs):
    return sum(1 for r in rs if r["status"] in INFRA_STATUSES)


def excluded_count(rs):
    return sum(1 for r in rs if r["status"] in EXCLUDED_STATUSES)


def go_compile_rate(rs):
    ts = [r for r in rs if r["cat"] == "go" and r["status"] not in EXCLUDED_STATUSES]
    return (sum(1 for r in ts if r.get("compiled")) / len(ts)) if ts else None


def agent_stats(rs):
    ts = [r for r in rs if r["cat"] == "agent"
          and r["status"] not in EXCLUDED_STATUSES and r.get("steps") is not None]
    if not ts:
        return {"steps": None, "invalid": None}
    return {"steps": statistics.fmean([r["steps"] for r in ts]),
            "invalid": sum(int(r.get("invalid_calls") or 0) for r in ts)}


def plan_stats(rs):
    ts = [r for r in rs if r["cat"] == "plan" and r["status"] not in EXCLUDED_STATUSES]
    if not ts:
        return {"first": None, "repair": None, "fallback": None, "disc": None}
    n = len(ts)
    discs = [r["verify_disc"] for r in ts if r.get("verify_disc") is not None]
    return {"first": sum(1 for r in ts if r.get("plan_first")) / n,
            "repair": sum(1 for r in ts if r.get("plan_repaired")) / n,
            "fallback": sum(1 for r in ts if r.get("plan_fallback")) / n,
            "disc": (sum(discs) / len(discs)) if discs else None}


def pct(v):
    return "–" if v is None else "%.0f%%" % (100 * v)


def num(v, nd=1):
    if v is None:
        return "–"
    try:
        return "%.*f" % (nd, float(v))
    except Exception:
        return "–"


def _fmt_table(hdr, data):
    w = [max(len(str(x[i])) for x in [hdr] + data) for i in range(len(hdr))]
    fmt = lambda row: "  ".join(str(c).rjust(w[i]) if i else str(c).ljust(w[i])
                                for i, c in enumerate(row))
    LOG.say(fmt(hdr)); LOG.say("-" * len(fmt(hdr)))
    for d in data:
        LOG.say(fmt(d))


def print_table(rows, cfg):
    title = ("Подбор под профиль %s (%d модел.)" % (cfg.profile, len(rows))) if cfg.profile \
        else "Общий анализ возможностей (%d модел.)" % len(rows)
    LOG.say(""); LOG.say("Итоги: " + title)
    hdr = ["Model"] + [c.capitalize() for c in CATEGORIES] + \
          ["Skill", "GoCmp", "Total", "Infra", "pp t/s", "tg t/s", "ASteps", "AInv"]
    if cfg.profile:
        hdr += ["Profile", "Cov"]
    data = []
    for r in rows:
        s = r.get("speed") or {}
        ag = r.get("agent") or {}
        passed, total = total_checks(r["tasks"])
        exc = excluded_count(r["tasks"])
        total_str = ("%d/%d%s" % (passed, total, "*" if exc else "")) if total else "–"
        ni = infra_count(r["tasks"])
        row = [r["name"]] + [pct(r["cats"].get(c)) for c in CATEGORIES] + \
              [pct(r["skill"]), pct(r.get("go_compile")), total_str,
               str(ni) if ni else "–", num(s.get("pp")), num(s.get("tg")),
               num(ag.get("steps"), 1),
               str(ag["invalid"]) if ag.get("invalid") is not None else "–"]
        if cfg.profile:
            ps = (r.get("profiles") or {}).get(cfg.profile) or {}
            row += [pct(ps.get("score")), pct(ps.get("coverage"))]
        data.append(row)
    _fmt_table(hdr, data)
    LOG.say("")
    LOG.say("Skill — среднее по категориям; GoCmp — доля Go-задач, где код скомпилировался.")
    LOG.say("Total — пройденные/все проверки; * — есть skip/infra: знаменатель отличается.")
    LOG.say("Infra — сбои стенда, НЕ учтены в оценках.")
    LOG.say("pp/tg — llama-bench (pp%d/tg%d, %d повтора): префилл и генерация, tok/s."
            % (BENCH_PP, BENCH_TG, BENCH_REPS))
    LOG.say("Контракты llama-runner привязаны к версии %s (RUNNER_PIN)." % RUNNER_PIN)
    if cfg.profile:
        LOG.say("Profile — взвешенный счёт профиля %s; Cov — покрытие полного набора задач профиля." % cfg.profile)


def print_profile_winners(rows):
    LOG.say(""); LOG.say("Лучшие кандидаты по профилям llama-runner (по тем же прогонам):")
    data = []
    for name, spec in PROFILE_SPECS.items():
        ranked = rank_models(rows, spec)
        if ranked:
            r, ps = ranked[0]
            data.append([name, r["name"], pct(ps["score"]), pct(ps["coverage"]),
                         num((r.get("speed") or {}).get("tg"))])
        else:
            data.append([name, "–", "–", "–", "–"])
    _fmt_table(["Profile", "Model", "Score", "Cov", "tg t/s"], data)
    LOG.say("Cov < 100%% — часть задач профиля не прогонялась (quick/limit/skip): вердикт предварительный.")


def print_recommendation(rec, cfg):
    LOG.say(""); LOG.say("═══ Рекомендация для профиля %s ═══" % rec["profile"])
    ch = rec.get("chosen")
    if not ch:
        LOG.say("  нет подходящей модели: %s" % rec.get("reason", "нет данных"))
        return
    LOG.say("  модель:   %s" % ch["name"])
    LOG.say("  путь:     %s" % ch["path"])
    LOG.say("  счёт:     %s (покрытие %s)" % (pct(ch["score"]), pct(ch["coverage"])))
    LOG.say("  скорость: pp %s t/s · tg %s t/s (llama-bench)" % (num(ch["pp_ts"]), num(ch["tg_ts"])))
    cats = ", ".join("%s=%s" % (c, pct(v)) for c, v in ch["cats"].items() if v is not None)
    LOG.say("  категории: %s" % (cats or "–"))
    if ch["ctx_profile"]:
        if ch["ctx_verified"] and ch["ctx_verified"] < ch["ctx_profile"] * 0.5:
            LOG.say("  ⚠ контекст профиля %d, needle подтвердил только %d токенов"
                    % (ch["ctx_profile"], ch["ctx_verified"]))
        elif ch["ctx_verified"]:
            LOG.say("  контекст: профиль %d, подтверждено needle до %d токенов"
                    % (ch["ctx_profile"], ch["ctx_verified"]))
    if ch["coverage"] < 1.0:
        LOG.say("  ⚠ покрытие %s — часть задач профиля не измерена" % pct(ch["coverage"]))
    LOG.say("")
    LOG.say("  Внесите в %s (%s):" % (rec["config"], rec["suggested"]["target"]))
    LOG.say('    "model": "%s"' % rec["suggested"]["model"])
    LOG.say("  Алиас профиля менять не нужно — llama-runner публикует настроенный alias.")
    if len(rec.get("ranking") or []) > 1:
        LOG.say(""); LOG.say("  Ранжирование:")
        _fmt_table(["#", "Model", "Score", "Cov", "tg t/s"],
                   [[str(i + 1), x["name"], pct(x["score"]), pct(x["coverage"]),
                     num(x["tg_ts"])] for i, x in enumerate(rec["ranking"])])


def print_details(rows):
    LOG.say(""); LOG.say("Провалы по заданиям:")
    any_bad = False
    for r in rows:
        bad = [t for t in r["tasks"]
               if t["status"] not in EXCLUDED_STATUSES and not t["ok"]]
        if not bad:
            continue
        any_bad = True; LOG.say("  %s:" % r["name"])
        for t in bad:
            LOG.say("    %-20s %-6s %s" % (t["id"], t["cat"], (t["detail"] or "")[:110]))
            if LOG.verbose_fails and t.get("response"):
                LOG.say("      Ответ (первые 200 симв): %s" % t["response"][:200].replace("\n", " "))
    if not any_bad:
        LOG.say("  нет — все выполненные задания пройдены")
    any_infra = False
    for r in rows:
        bad = [t for t in r["tasks"] if t["status"] in INFRA_STATUSES]
        if not bad:
            continue
        if not any_infra:
            LOG.say(""); LOG.say("Инфраструктурные сбои (исключены из оценок):")
        any_infra = True
        LOG.say("  %s:" % r["name"])
        for t in bad:
            LOG.say("    %-20s %-6s %s" % (t["id"], t["cat"], (t["detail"] or "")[:110]))


# ============================ Артефакты и resume ============================
def fingerprint(d):
    return hashlib.sha1(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def script_sha():
    """Хеш байтов скрипта стенда — эпоха фикстур/промптов/грейдеров между коммитами
    (ISSUES #2): без него --resume и results.json не отличали несовместимые прогоны."""
    try:
        return hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:16]
    except OSError:
        return ""


def git_info():
    """Git-состояние репозитория стенда: коммит и признак грязного дерева.
    Вне git-репозитория — пустые строки (прогон не должен падать)."""
    d = Path(__file__).resolve().parent

    def _g(*args):
        try:
            r = run_cmd(["git", "-C", str(d)] + list(args), timeout=10)
            return (r["out"] or "").strip()
        except Exception:
            return ""

    sha = _g("rev-parse", "HEAD")
    return {"git_sha": sha,
            "git_dirty": "1" if _g("status", "--porcelain") else ("0" if sha else "")}


def model_key(mp):
    st = Path(mp).stat()
    return {"name": Path(mp).name, "size": st.st_size, "mtime": int(st.st_mtime)}


def save_results(rows, cfg, recommendation=None):
    out = Path(cfg.results_dir)
    payload = {"version": VERSION, "script_sha": script_sha(),
               "config": cfg.public(), "models": rows}
    if recommendation is not None:
        payload["recommendation"] = recommendation
    tmp = out / "results.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out / "results.json")
    cols = ["model", "skill", "go_compile"] + list(CATEGORIES) + \
           ["total_passed", "total_checks", "excluded", "infra_errors",
            "agent_steps", "agent_invalid", "pp_ts", "tg_ts", "ctx_slot",
            "plan_first", "plan_repair", "plan_fallback"] + \
           ["p_" + p for p in PROFILE_SPECS] + ["profile", "profile_score", "coverage"]
    lines = ["\t".join(cols)]
    for r in rows:
        s = r.get("speed") or {}
        ag = r.get("agent") or {}
        ps = r.get("plan") or {}
        passed, total = total_checks(r["tasks"])
        prof = (r.get("profiles") or {}).get(cfg.profile) if cfg.profile else None
        vals = [r["name"], r["skill"], r.get("go_compile")] + \
               [r["cats"].get(c) for c in CATEGORIES] + \
               [passed, total, excluded_count(r["tasks"]), infra_count(r["tasks"]),
                ag.get("steps"), ag.get("invalid"), s.get("pp"), s.get("tg"),
                r.get("ctx_slot"), ps.get("first"), ps.get("repair"), ps.get("fallback")] + \
               [((r.get("profiles") or {}).get(p) or {}).get("score") for p in PROFILE_SPECS] + \
               [cfg.profile or "", (prof or {}).get("score"), (prof or {}).get("coverage")]
        lines.append("\t".join("" if v is None else str(v) for v in vals))
    (out / "results.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    md = ["# Прогон gguf_skill_bench v%s" % VERSION, "",
          "Режим: %s" % ("подбор профиля **%s**" % cfg.profile if cfg.profile
                         else "общий анализ возможностей"), ""]
    if recommendation and recommendation.get("chosen"):
        ch = recommendation["chosen"]
        md += ["## Рекомендация: %s → %s" % (recommendation["profile"], ch["name"]), "",
               "- путь: `%s`" % ch["path"],
               "- счёт: %s (покрытие %s)" % (pct(ch["score"]), pct(ch["coverage"])),
               "- скорость: pp %s t/s · tg %s t/s (llama-bench)" % (num(ch["pp_ts"]), num(ch["tg_ts"])),
               "- внести в `%s` (%s): `\"model\": \"%s\"`" % (
                   recommendation["config"], recommendation["suggested"]["target"],
                   recommendation["suggested"]["model"]), ""]
    md += ["## Возможности", "",
           "| Model | " + " | ".join(c.capitalize() for c in CATEGORIES) +
           " | Skill | pp t/s | tg t/s |",
           "|---|" + "---:|" * (len(CATEGORIES) + 3)]
    for r in rows:
        s = r.get("speed") or {}
        md.append("| %s | %s | %s | %s | %s |" % (
            r["name"], " | ".join(pct(r["cats"].get(c)) for c in CATEGORIES),
            pct(r["skill"]), num(s.get("pp")), num(s.get("tg"))))
    md += ["", "## Профили llama-runner", "",
           "| Model | " + " | ".join(PROFILE_SPECS) + " |",
           "|---|" + "---:|" * len(PROFILE_SPECS)]
    for r in rows:
        md.append("| %s | %s |" % (r["name"], " | ".join(
            pct(((r.get("profiles") or {}).get(p) or {}).get("score")) for p in PROFILE_SPECS)))
    md += ["", "_Значения со skip/infra исключены из знаменателей; покрытие профиля — в results.json._",
           "", "## Окружение", "", "```json",
           json.dumps(cfg.env_info, ensure_ascii=False, indent=1), "```"]
    inc = sum(1 for r in rows if r.get("interrupted"))
    if inc:
        md += ["", "⚠ Прервано моделей: %d. Продолжить: --resume." % inc]
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    if recommendation is not None:
        (out / "recommendation.json").write_text(
            json.dumps(recommendation, ensure_ascii=False, indent=2), encoding="utf-8")


def load_resume(cfg):
    p = Path(cfg.results_dir) / "results.json"
    if not p.exists():
        LOG.warn("--resume: results.json не найден — начинаю заново")
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        LOG.warn("--resume: не читается results.json (%s) — начинаю заново" % e)
        return {}
    if data.get("version") != VERSION:
        LOG.warn("--resume: версия результатов %s != %s — начинаю заново"
                 % (data.get("version"), VERSION))
        return {}
    # ISSUES #2: стенд менялся между прогонами (фикстуры/промпты/грейдеры) —
    # resume без совпадения хеша скрипта смешал бы несовместимые эпохи.
    cur_sha = script_sha()
    old_sha = data.get("script_sha") or ""
    if not old_sha:
        LOG.warn("--resume: в результатах нет script_sha (старый стенд) — начинаю заново")
        return {}
    if old_sha != cur_sha:
        LOG.warn("--resume: script_sha результатов %s != %s — стенд менялся между прогонами; начинаю заново"
                 % (old_sha, cur_sha))
        return {}
    return {r["name"]: r for r in (data.get("models") or [])
            if isinstance(r, dict) and r.get("name")}


def find_models(dirs):
    out, seen = [], set()
    for d in dirs:
        for p in sorted(Path(d).expanduser().iterdir()):
            if not p.is_file() or p.suffix.lower() != ".gguf":
                continue
            if "mmproj" in p.name.lower():
                continue
            m = re.search(r"-(\d{5})-of-\d{5}\.gguf$", p.name, re.I)
            if m and m.group(1) != "00001":
                continue
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            out.append(p)
    return out


# ============================ Self-test ============================
REF_GO = {
    "go_hello": textwrap.dedent("""\
        package skill
        func Five() int { return 5 }
        """),
    "go_durations_simple": textwrap.dedent("""\
        package skill
        import (
        \t"strings"
        \t"time"
        )
        func SumSeconds(spec string) (int, error) {
        \tif strings.TrimSpace(spec) == "" { return 0, nil }
        \ttotal := 0.0
        \tfor _, part := range strings.Split(spec, ",") {
        \t\tp := strings.Join(strings.Fields(part), "")
        \t\td, err := time.ParseDuration(p)
        \t\tif err != nil { return 0, err }
        \t\ttotal += d.Seconds()
        \t}
        \treturn int(total), nil
        }
        """),
    "go_topk": textwrap.dedent("""\
        package skill
        import "sort"
        func TopK(counts map[string]int, k int) []string {
        \tkeys := make([]string, 0, len(counts))
        \tfor key := range counts { keys = append(keys, key) }
        \tsort.Slice(keys, func(i, j int) bool {
        \t\tif counts[keys[i]] != counts[keys[j]] { return counts[keys[i]] > counts[keys[j]] }
        \t\treturn keys[i] < keys[j]
        \t})
        \tif k <= 0 { return []string{} }
        \tif k > len(keys) { k = len(keys) }
        \treturn keys[:k]
        }
        """),
    "go_fix_median": textwrap.dedent("""\
        package skill
        import "sort"
        func Median(xs []int) float64 {
        \tif len(xs) == 0 { return 0 }
        \tcp := append([]int(nil), xs...)
        \tsort.Ints(cp)
        \tn := len(cp)
        \tif n%2 == 1 { return float64(cp[n/2]) }
        \treturn float64(cp[n/2-1]+cp[n/2]) / 2
        }
        """),
    "go_handler": textwrap.dedent("""\
        package skill
        import (
        \t"encoding/json"
        \t"net/http"
        \t"sync"
        )
        type counter struct {
        \tmu sync.Mutex
        \tn  int
        }
        func (c *counter) ServeHTTP(w http.ResponseWriter, r *http.Request) {
        \tswitch {
        \tcase r.Method == http.MethodPost && r.URL.Path == "/inc":
        \t\tc.mu.Lock(); c.n++; c.mu.Unlock()
        \t\tw.WriteHeader(http.StatusOK)
        \tcase r.Method == http.MethodGet && r.URL.Path == "/count":
        \t\tc.mu.Lock(); n := c.n; c.mu.Unlock()
        \t\tw.Header().Set("Content-Type", "application/json")
        \t\tjson.NewEncoder(w).Encode(map[string]int{"count": n})
        \tdefault:
        \t\thttp.NotFound(w, r)
        \t}
        }
        func NewCounterHandler() http.Handler { return &counter{} }
        """),
}
REF_GO["go_durations_full"] = REF_GO["go_durations_simple"]

BAD_GO = {
    "go_hello": "package skill\nfunc Five() int { return 4 }\n",
    "go_durations_simple": "package skill\nfunc SumSeconds(spec string) (int, error) { return 0, nil }\n",
    "go_topk": textwrap.dedent("""\
        package skill
        import "sort"
        func TopK(counts map[string]int, k int) []string {
        \tkeys := make([]string, 0, len(counts))
        \tfor key := range counts { keys = append(keys, key) }
        \tsort.Strings(keys)
        \tif k > len(keys) { k = len(keys) }
        \tif k < 0 { k = 0 }
        \treturn keys[:k]
        }
        """),
    "go_fix_median": textwrap.dedent("""\
        package skill
        import "sort"
        func Median(xs []int) float64 {
        \tif len(xs) == 0 { return 0 }
        \tsort.Ints(xs)
        \treturn float64(xs[len(xs)/2])
        }
        """),
    "go_handler": textwrap.dedent("""\
        package skill
        import (
        \t"encoding/json"
        \t"net/http"
        )
        type counter struct{ n int }
        func (c *counter) ServeHTTP(w http.ResponseWriter, r *http.Request) {
        \tif r.URL.Path == "/inc" {
        \t\tc.n++
        \t\tw.WriteHeader(http.StatusOK)
        \t\treturn
        \t}
        \tjson.NewEncoder(w).Encode(map[string]int{"count": c.n})
        }
        func NewCounterHandler() http.Handler { return &counter{} }
        """),
}
BAD_GO["go_durations_full"] = BAD_GO["go_durations_simple"]

REF_HTML = {
    "html_skeleton": (
        '<!DOCTYPE html>\n<html lang="ru">\n<head>\n<meta charset="utf-8">\n'
        '<title>Отчёт</title>\n</head>\n<body>\n<h1>Итоги проверки</h1>\n'
        '<p>Сервер запущен и отвечает на запросы.</p>\n'
        '<p>Ошибок не обнаружено, журнал чист.</p>\n</body>\n</html>\n'),
    "html_form": (
        '<!DOCTYPE html>\n<html lang="ru">\n<head>\n<meta charset="utf-8">\n'
        '<title>Регистрация</title>\n</head>\n<body>\n'
        '<form action="/register" method="post">\n'
        '<label for="login">Логин</label>\n'
        '<input type="text" name="login" id="login" required>\n'
        '<label for="email">Почта</label>\n'
        '<input type="email" name="email" id="email" required>\n'
        '<label for="pass">Пароль</label>\n'
        '<input type="password" name="pass" id="pass" required minlength="8">\n'
        '<button type="submit">Создать аккаунт</button>\n'
        '</form>\n</body>\n</html>\n'),
    "html_table": (
        '<!DOCTYPE html>\n<html lang="ru">\n<head>\n<meta charset="utf-8">\n'
        '<title>Тарифы</title>\n</head>\n<body>\n<table>\n'
        '<caption>Тарифы</caption>\n'
        '<thead>\n<tr><th>Тариф</th><th>Цена</th><th>Срок</th></tr>\n</thead>\n'
        '<tbody>\n<tr><td>Базовый</td><td>100</td><td>1 мес</td></tr>\n'
        '<tr><td>Стандарт</td><td>250</td><td>3 мес</td></tr>\n'
        '<tr><td>Про</td><td>600</td><td>12 мес</td></tr>\n</tbody>\n'
        '</table>\n</body>\n</html>\n'),
    "html_semantic": (
        '<!DOCTYPE html>\n<html lang="ru">\n<head>\n<meta charset="utf-8">\n'
        '<title>Документация</title>\n</head>\n<body>\n'
        '<header>\n<h1>Документация</h1>\n<nav>\n<ul>\n'
        '<li><a href="#intro">Введение</a></li>\n'
        '<li><a href="#usage">Использование</a></li>\n'
        '<li><a href="#faq">Вопросы</a></li>\n'
        '</ul>\n</nav>\n</header>\n<main>\n'
        '<section id="intro"><h2>Введение</h2><p>Описание проекта.</p></section>\n'
        '<section id="usage"><h2>Использование</h2><p>Как запускать.</p></section>\n'
        '<section id="faq"><h2>Вопросы</h2><p>Частые вопросы.</p></section>\n'
        '</main>\n<footer><p>Автор: команда.</p></footer>\n</body>\n</html>\n'),
}
BAD_HTML = {
    "html_skeleton": (
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<title>Отчёт</title>\n</head>\n<body>\n<h1>Итоги проверки</h1>\n'
        '<p>Один абзац.</p>\n</body>\n</html>\n'),
    "html_form": (
        '<!DOCTYPE html>\n<html lang="ru">\n<head>\n<meta charset="utf-8">\n'
        '<title>Регистрация</title>\n</head>\n<body>\n'
        '<form action="/register" method="post">\n'
        '<label>Логин</label>\n<input type="text" name="login" id="login" required>\n'
        '<label>Почта</label>\n<input type="email" name="email" id="email" required>\n'
        '<label>Пароль</label>\n'
        '<input type="password" name="pass" id="pass" required minlength="4">\n'
        '<button type="submit">Создать аккаунт</button>\n'
        '</form>\n</body>\n</html>\n'),
    "html_table": (
        '<!DOCTYPE html>\n<html lang="ru">\n<head>\n<meta charset="utf-8">\n'
        '<title>Тарифы</title>\n</head>\n<body>\n<table>\n'
        '<caption>Тарифы</caption>\n'
        '<thead>\n<tr><th>Тариф</th><th>Цена</th><th>Срок</th></tr>\n</thead>\n'
        '<tbody>\n<tr><td>Базовый</td><td>999</td><td>1 мес</td></tr>\n'
        '<tr><td>Стандарт</td><td>250</td><td>3 мес</td></tr>\n'
        '<tr><td>Про</td><td>600</td><td>12 мес</td></tr>\n</tbody>\n'
        '</table>\n</body>\n</html>\n'),
    "html_semantic": (
        '<!DOCTYPE html>\n<html lang="ru">\n<head>\n<meta charset="utf-8">\n'
        '<title>Документация</title>\n</head>\n<body>\n'
        '<header>\n<h1>Документация</h1>\n<nav>\n<ul>\n'
        '<li><a href="#intro">Введение</a></li>\n'
        '<li><a href="#usage">Использование</a></li>\n'
        '<li><a href="#faq">Вопросы</a></li>\n'
        '</ul>\n</nav>\n</header>\n<main>\n<h1>Ещё заголовок</h1>\n'
        '<section id="intro"><h2>Введение</h2><p>Описание проекта.</p></section>\n'
        '<section id="usage"><h2>Использование</h2><p>Как запускать.</p></section>\n'
        '<section id="questions"><h2>Вопросы</h2><p>Частые вопросы.</p></section>\n'
        '</main>\n<footer><p>Автор: команда.</p></footer>\n</body>\n</html>\n'),
}


def _fix_clamp(sb):
    sb.write_file("clamp.go", textwrap.dedent("""\
        package skill
        func Clamp(v, lo, hi int) int {
        \tif v < lo { return lo }
        \tif v > hi { return hi }
        \treturn v
        }
        """))


def _fix_rename(sb):
    sb.write_file("api.go", textwrap.dedent("""\
        package skill
        func NewName(xs []int) int {
        \ts := 0
        \tfor _, x := range xs { s += x }
        \treturn s
        }
        """))
    sb.write_file("caller.go", "package skill\nfunc Total(xs []int) int { return NewName(xs) * 2 }\n")


def _fix_report(sb):
    sb.write_file("answer.json", json.dumps({"total_bytes": 5800, "n_errors": 3,
                                             "top_host": "alpha"}, ensure_ascii=False))


def _fix_sum(sb):
    sb.write_file("sum.go", 'package skill\n'
                            'func Sum(xs []int) int {\n'
                            '\ttotal := 0\n'
                            '\tfor _, x := range xs { total += x }\n'
                            '\treturn total\n'
                            '}\n')
    sb.exec_tool("run_go", {"args": ["test", "./..."]})


def _fix_report_tie(sb):
    sb.write_file("answer.json", json.dumps(
        {"total_bytes": 2500, "n_errors": 1, "top_host": "alpha"}, ensure_ascii=False))


AGENT_FIX = {"agent_fix_go": _fix_clamp, "agent_rename": _fix_rename,
             "agent_report": _fix_report, "agent_fix_test": _fix_sum,
             "agent_report_tie": _fix_report_tie}


class _FakeChat:
    def __init__(self, script):
        self.script = list(script); self.i = 0; self.seen = []

    def ask(self, messages, max_tokens=1024, tools=None, response_format=None, timeout=None):
        self.seen.append([dict(m) for m in messages])
        s = self.script[min(self.i, len(self.script) - 1)]; self.i += 1
        return {"content": s, "reasoning": "", "tool_calls": [], "finish": "stop",
                "usage": {}, "elapsed": 0.0}


def self_test(a):
    fails = []

    def check(name, cond, extra=""):
        print("  %s %s%s" % ("✅" if cond else "❌", name, (" — " + extra) if extra else ""),
              flush=True)
        if not cond:
            fails.append(name)

    if not go_bin():
        print("❌ go не найден в PATH — self-test невозможен")
        return 2
    cache = Path(a.gocache).expanduser().resolve(); cache.mkdir(parents=True, exist_ok=True)
    print("Self-test стенда v%s" % VERSION)
    print("go: %s | gofmt: %s | race: %s" % (go_bin(), gofmt_bin() or "нет",
                                            "доступен" if race_available() else "НЕдоступен"))
    print("-" * 60)
    with tempfile.TemporaryDirectory(prefix="skillself_") as td:
        td = Path(td)

        def grade_code(task, code, tag):
            ws = td / ("%s_%s" % (task["id"], tag))
            go_module(ws, {"solution.go": code + "\n", "hidden_test.go": task["tests"]})
            return go_test(ws, cache, race=task.get("race", False))

        print("Go: эталоны и антиэталоны")
        for t in GO_TASKS:
            r = grade_code(t, REF_GO[t["id"]], "ref")
            check("%s эталон" % t["id"], r["ok"],
                  "%d/%d%s" % (r["passed"], r["total"], " race" if r["race"] else ""))
            r = grade_code(t, BAD_GO[t["id"]], "bad")
            check("%s антиэталон отвергнут" % t["id"], not r["ok"],
                  "%d/%d" % (r["passed"], r["total"]))
        print("-" * 60); print("Go: извлечение кода из «грязных» ответов")
        t = next(x for x in GO_TASKS if x["id"] == "go_topk")
        ref = REF_GO["go_topk"]
        lines = ref.splitlines()
        split = next((i for i, l in enumerate(lines) if l.startswith("func ")), len(lines) // 2)
        part1, part2 = "\n".join(lines[:split]), "\n".join(lines[split:])
        cases = {
            "проза + fence": "Вот решение:\n```go\n" + ref + "\n```\nГотово, обращайтесь.",
            "два блока": "Сначала импорты:\n```go\n" + part1 + "\n```\nТеперь код:\n```go\n" + part2 + "\n```",
            "незакрытый fence": "Решение:\n```go\n" + ref,
            "сырой код + проза": ref + "\nНадеюсь, это подходит! Функция сортирует ключи.",
            "блок без языка": "```\n" + ref + "\n```",
        }
        for name, payload in cases.items():
            code, diag, meta = extract_code_with_diag(payload, expect_pkg="skill")
            r = grade_code(t, code, "x%d" % abs(hash(name)))
            check("извлечение: %s" % name, r["ok"], diag)
        code, diag, meta = extract_code_with_diag(
            "```go\npackage main\nfunc Five() int { return 5 }\n```", expect_pkg="skill")
        r = grade_code(next(x for x in GO_TASKS if x["id"] == "go_hello"), code, "pkgmain")
        check("package main отвергнут", (not r["ok"]) and meta.get("package") == "main", diag)
        print("-" * 60); print("HTML: эталоны и антиэталоны")
        for t in HTML_TASKS:
            ch = t["grade"](parse_html(REF_HTML[t["id"]]))
            check("%s эталон" % t["id"], all(ch.values()), str(ch))
            ch = t["grade"](parse_html(BAD_HTML[t["id"]]))
            check("%s антиэталон отвергнут" % t["id"], not all(ch.values()),
                  ", ".join(k for k, v in ch.items() if not v))
        href = REF_HTML["html_skeleton"]
        hcases = {
            "проза + fence": "Вот файл:\n```html\n" + href + "\n```\nГотово.",
            "сырой + проза": href + "\nНадеюсь, подходит!",
            "блок без языка": "```\n" + href + "\n```",
        }
        for name, payload in hcases.items():
            code, diag = extract_html_with_diag(payload)
            ch = HTML_TASKS[0]["grade"](parse_html(code))
            check("html извлечение: %s" % name, all(ch.values()), diag)
        check("html: незакрытый тег ловится",
              bool(parse_html("<html><body><div><p>x</p></body></html>").errors))
        check("html: непарный закрывающий ловится",
              bool(parse_html("<html><body></p></body></html>").errors))
        check("html: void-теги не требуют закрытия",
              not parse_html(REF_HTML["html_form"]).errors)
        print("-" * 60); print("llama-bench")
        bj = json.dumps([
            {"n_prompt": BENCH_PP, "n_gen": 0, "avg_ts": 120.5, "stddev_ts": 1.2,
             "n_gpu_layers": 99, "flash_attn": 1, "type_k": "q4_0", "type_v": "q4_0",
             "build_commit": "abc1234"},
            {"n_prompt": 0, "n_gen": BENCH_TG, "avg_ts": 23.4, "stddev_ts": 0.3,
             "n_gpu_layers": 99, "build_commit": "abc1234"},
        ])
        sp = parse_bench_json(bj)
        check("bench: pp/tg из JSON",
              sp.get("pp") == 120.5 and sp.get("tg") == 23.4 and sp.get("source") == "llama-bench",
              str({k: sp.get(k) for k in ("pp", "tg")}))
        check("bench: мусор → error", bool(parse_bench_json("не json").get("error")))
        check("bench: пустой массив → error", bool(parse_bench_json("[]").get("error")))
        sp2 = parse_bench_json(json.dumps([
            {"n_prompt": BENCH_PP, "n_gen": 0, "samples_ts": [10.0, 12.0]}]))
        check("bench: fallback на samples_ts", sp2.get("pp") == 11.0, str(sp2.get("pp")))
        ba = bench_args_from_server_args(
            ["-c", "131072", "-b", "2048", "-ub", "256", "-fa", "auto",
             "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
             "-ngl", "999", "--reasoning", "off", "--jinja"])
        check("bench: маппинг аргументов сервера",
              ba == ["-b", "2048", "-ub", "256", "-ctk", "q4_0", "-ctv", "q4_0", "-ngl", "999"],
              " ".join(ba))
        check("bench: -fa on → 1, auto пропускается",
              bench_args_from_server_args(["-fa", "on"]) == ["-fa", "1"]
              and bench_args_from_server_args(["-fa", "auto"]) == [])
        check("bench: значения через =",
              bench_args_from_server_args(["--cache-type-k=q8_0", "-ngl=40"])
              == ["-ctk", "q8_0", "-ngl", "40"])
        check("bench: причина падения из stderr, без '['",
              "failed to load model" in _bench_failure_detail(
                  {"err": "llama_bench: error: failed to load model 'x'\n"}))
        def _fake_gguf(path, pre):
            def s(x):
                b = x.encode("utf-8")
                return struct.pack("<Q", len(b)) + b
            buf = b"GGUF" + struct.pack("<I", 3)
            buf += struct.pack("<Q", 0) + struct.pack("<Q", 3)
            buf += s("general.architecture") + struct.pack("<I", 8) + s("qwen3moe")
            buf += s("tokenizer.ggml.scores") + struct.pack("<I", 9)
            buf += struct.pack("<I", 6) + struct.pack("<Q", 3) + struct.pack("<3f", 1.0, 2.0, 3.0)
            buf += s("tokenizer.ggml.pre") + struct.pack("<I", 8) + s(pre)
            Path(path).write_bytes(buf)

        gguf_p = td / "fake.gguf"
        _fake_gguf(gguf_p, "qwen4")
        check("gguf: tokenizer.ggml.pre читается из заголовка",
              gguf_metadata_string(gguf_p, "tokenizer.ggml.pre") == "qwen4")
        oa, pre = pretokenizer_override_args(gguf_p)
        # Хвост T-050 закрыт: b13042 понимает qwen4 нативно — подмена не нужна.
        check("gguf: qwen4 нативен, override не нужен",
              pre == "qwen4" and oa == [], " ".join(oa))
        # механизм fallback жив для будущих неизвестных пре-токенизаторов
        _saved_fb = dict(PRE_TOKENIZER_FALLBACKS)
        PRE_TOKENIZER_FALLBACKS["futuretok"] = "llama3"
        _fake_gguf(gguf_p, "futuretok")
        oa2, pre2 = pretokenizer_override_args(gguf_p)
        check("gguf: механизм fallback работает для неизвестных",
              pre2 == "futuretok"
              and oa2 == ["--override-kv", "tokenizer.ggml.pre=str:llama3"])
        PRE_TOKENIZER_FALLBACKS.clear(); PRE_TOKENIZER_FALLBACKS.update(_saved_fb)
        check("gguf: ручной override не дублируется",
              pretokenizer_override_args(
                  gguf_p, taken=["--override-kv", "tokenizer.ggml.pre=str:x"])[0] == [])
        _fake_gguf(gguf_p, "llama3")
        check("gguf: другие модели не трогаются", pretokenizer_override_args(gguf_p)[0] == [])
        (td / "notgguf.bin").write_bytes(b"hello world")
        check("gguf: не-GGUF → пусто",
              gguf_metadata_string(td / "notgguf.bin", "tokenizer.ggml.pre") == "")
        check("kv: ключ распознан в обеих формах",
              _has_kv_key(["--override-kv", "tokenizer.ggml.pre=str:qwen35"], "tokenizer.ggml.pre")
              and _has_kv_key(["--override-kv=tokenizer.ggml.pre=str:qwen35"], "tokenizer.ggml.pre")
              and not _has_kv_key(["--override-kv", "tokenizer.ggml.model=str:gpt2"],
                                  "tokenizer.ggml.pre"))
        check("bench: --override-kv пробрасывается",
              bench_args_from_server_args(
                  ["-ngl", "5", "--override-kv", "tokenizer.ggml.pre=str:qwen35"])
              == ["-ngl", "5", "--override-kv", "tokenizer.ggml.pre=str:qwen35"])
        c = Chat("http://127.0.0.1:1", "m")
        check("chat: неизвестная скорость → щедрый таймаут", c._timeout(1200) >= 1200)
        c.set_tps(50.0)
        check("chat: известная скорость укорачивает таймаут", c._timeout(1200) <= 300)
        print("-" * 60); print("Агент: эталонная правка и отсутствие правки")
        for t in AGENT_TASKS:
            ws = td / ("agent_%s_ref" % t["id"]); ws.mkdir(parents=True, exist_ok=True)
            t["setup"](ws)
            sb = Sandbox(ws, cache, allow_go=t.get("go", False))
            AGENT_FIX[t["id"]](sb)
            g = grade_agent(t, sb)
            check("%s эталон" % t["id"], g["ok"], g["detail"][:90])
            ws = td / ("agent_%s_noop" % t["id"]); ws.mkdir(parents=True, exist_ok=True)
            t["setup"](ws)
            sb = Sandbox(ws, cache, allow_go=t.get("go", False))
            g = grade_agent(t, sb)
            check("%s без правки отвергнут" % t["id"], not g["ok"], g["detail"][:90])
        ws = td / "agent_collide"; ws.mkdir(parents=True, exist_ok=True)
        _setup_clamp(ws)
        sb = Sandbox(ws, cache, allow_go=True)
        _fix_clamp(sb)
        sb.write_file("my_test.go", "package skill\nimport \"testing\"\n"
                                    "func TestInside(t *testing.T) { if Clamp(1,0,2) != 1 { t.Fatal(\"x\") } }\n")
        g = grade_agent(next(x for x in AGENT_TASKS if x["id"] == "agent_fix_go"), sb)
        check("тест модели с конфликтующим именем не ломает грейд", g["ok"], g["detail"][:90])
        print("-" * 60); print("JSON-протокол агента")
        jcases = [
            ('{"tool": "read_file", "args": {"path": "a.go"}}', "read_file"),
            ('```json\n{"tool": "finish", "args": {}}\n```', "finish"),
            ('Сейчас прочитаю.\n{"tool": "read_file", "args": {"path": "x"}}\nПотом исправлю.', "read_file"),
            # сырой перевод строки внутри content — типичный вывод модели
            ('{"tool": "write_file", "args": {"content": "package skill\n// } { \\" }", "path": "a.go"}}', "write_file"),
            # корректно экранированные \n и кавычка внутри content
            ('{"tool": "write_file", "args": {"content": "package skill\\n// } { \\" }", "path": "a.go"}}', "write_file"),
            ('{"tool": "list_dir", "args": {}} {"tool": "finish", "args": {}}', "list_dir"),
        ]
        for i, (txt, want) in enumerate(jcases):
            act = _json_action(txt)
            check("json-действие #%d" % (i + 1), bool(act) and act["tool"] == want,
                  (act or {}).get("tool", "None"))
        check("мусор не распознан как действие", _json_action("просто текст без json") is None)
        _wc = _json_action('{"tool": "write_file", "args": {"content": "package skill\nfunc F() {}\n", "path": "a.go"}}')
        check("json: сырые переводы строк в content сохранены",
              bool(_wc) and _wc["args"].get("content") == "package skill\nfunc F() {}\n")
        check("json: ремонт только внутри строк",
              _json_loads_lenient('{\n"a": "x\ny"\n}') == {"a": "x\ny"})
        check("json: валидный JSON не переписывается",
              _json_loads_lenient('{"a": "x\\ny"}') == {"a": "x\ny"})
        check("json: неремонтируемый мусор → None", _json_loads_lenient('{"a": ') is None)
        check("мусор не распознан как действие", _json_action("просто текст без json") is None)
        print("-" * 60); print("Инфраструктура")
        check("num(None) — прочерк", num(None) == "–")
        check("num(0) — ноль", num(0) == "0.0")
        md = td / "models"; md.mkdir()
        for n in ("a.gguf", "mmproj-x.gguf", "big-00001-of-00003.gguf", "big-00002-of-00003.gguf"):
            (md / n).write_text("")
        names = [p.name for p in find_models([md])]
        check("mmproj исключён", "mmproj-x.gguf" not in names and "a.gguf" in names)
        check("шарды кроме первой исключены",
              "big-00001-of-00003.gguf" in names and "big-00002-of-00003.gguf" not in names)
        md2 = td / "models2"; md2.mkdir(); (md2 / "a.gguf").write_text("")
        check("несколько каталогов: дедупликация", len(find_models([md, md, md2])) == 3)
        fake_has = lambda f: f != "--bogus"
        fa, dr = filter_server_args(["-c", "16384", "--bogus", "off", "-np", "1", "--prio", "-1"],
                                    fake_has)
        check("неизвестный флаг вырезан вместе со значением",
              fa == ["-c", "16384", "-np", "1", "--prio", "-1"] and dr == ["--bogus"], str(fa))
        check("args_ctx парсит -c / --ctx-size=",
              args_ctx(["-c", "16384"]) == 16384 and args_ctx(["--ctx-size=8192"]) == 8192
              and args_ctx([]) == 4096)
        check("ручной оффлоад детектится",
              has_offload_flag(["-ngl", "40"]) and not has_offload_flag(["-c", "16384"]))
        print("-" * 60); print("Размышление: флаги и бюджеты")
        check("set_flag_value: замена off → on",
              set_flag_value(["-c", "32768", "--reasoning", "off"],
                             "--reasoning", "on")
              == ["-c", "32768", "--reasoning", "on"])
        check("set_flag_value: добавление отсутствующего",
              set_flag_value(["-c", "32768"], "--reasoning-budget", "4096")
              == ["-c", "32768", "--reasoning-budget", "4096"])
        check("set_flag_value: форма --flag=value заменяется",
              set_flag_value(["--reasoning=off", "-ngl", "40"], "--reasoning", "on")
              == ["--reasoning", "on", "-ngl", "40"])
        check("set_flag_value: дубли вычищаются",
              set_flag_value(["--reasoning", "off", "--reasoning=auto", "-c", "8192"],
                             "--reasoning", "on")
              == ["--reasoning", "on", "-c", "8192"])
        check("set_flag_value: отрицательное значение съедается целиком",
              set_flag_value(["--reasoning-budget", "-1"], "--reasoning-budget", "0")
              == ["--reasoning-budget", "0"])
        check("flag_value: последнее вхождение побеждает",
              flag_value(["--reasoning", "off", "--reasoning", "on"], "--reasoning") == "on")
        check("flag_value: обе формы и отсутствие",
              flag_value(["--reasoning=auto"], "--reasoning") == "auto"
              and flag_value(["-c", "8192"], "--reasoning") is None)
        check("reasoning_extra: off → 0",
              reasoning_extra_tokens(["--reasoning", "off", "--reasoning-budget", "4096"]) == 0)
        check("reasoning_extra: on + 4096 → 4096",
              reasoning_extra_tokens(["--reasoning", "on", "--reasoning-budget", "4096"]) == 4096)
        check("reasoning_extra: auto + 2048 → 2048",
              reasoning_extra_tokens(["--reasoning", "auto", "--reasoning-budget", "2048"]) == 2048)
        check("reasoning_extra: -1 и 0 → 0",
              reasoning_extra_tokens(["--reasoning", "on", "--reasoning-budget", "-1"]) == 0
              and reasoning_extra_tokens(["--reasoning", "on", "--reasoning-budget", "0"]) == 0)
        check("reasoning_extra: без бюджета → 0",
              reasoning_extra_tokens(["--reasoning", "on"]) == 0)
        cb = Chat("http://127.0.0.1:1", "m")
        check("chat: без размышления бюджет не меняется", cb._budget(400) == 400)
        cb.reasoning_extra = 4096
        check("chat: бюджет задачи + место под thinking", cb._budget(400) == 4496)
        check("chat: таймаут считается от полного бюджета",
              cb._timeout(cb._budget(400)) >= cb._timeout(400))
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
        for i in range(6):
            msgs.append({"role": "assistant", "content": "",
                         "tool_calls": [{"id": "c%d" % i,
                                         "function": {"name": "read_file", "arguments": "{}"}}]})
            msgs.append({"role": "tool", "tool_call_id": "c%d" % i, "content": "X" * 1000})
        tail_before = [dict(m) for m in msgs[-6:]]
        npr = prune_messages(msgs, keep_last=6)
        check("prune сворачивает середину", npr > 0 and "свёрнуто" in msgs[3]["content"])
        check("prune не трогает голову/хвост",
              msgs[0]["content"] == "S" and msgs[1]["content"] == "U"
              and all(msgs[-6:][i]["content"] == tail_before[i]["content"] for i in range(6)))
        check("tool_calls сохранены при prune",
              all(m.get("tool_calls") for m in msgs if m["role"] == "assistant"))
        ws = td / "agent_budget"; ws.mkdir()
        _setup_report(ws)
        sb = Sandbox(ws, cache, allow_go=False)
        task = next(t for t in AGENT_TASKS if t["id"] == "agent_report")
        ns = argparse.Namespace(max_steps=4, agent_timeout=30, agent_max_tokens=64,
                                ctx_tokens=0)
        fc = _FakeChat(["Осмотрю файлы.", '{"tool": "finish", "args": {}}'])
        run = run_agent(fc, task, sb, ns)
        check("fallback не сбрасывает бюджет шагов",
              run["steps"] == 2 and run["protocol_switches"] == 1 and run["finished"],
              "steps=%d switches=%d" % (run["steps"], run["protocol_switches"]))
        ns1 = argparse.Namespace(max_steps=1, agent_timeout=30, agent_max_tokens=64,
                                 ctx_tokens=0)
        fc1 = _FakeChat(["Осмотрю файлы.", '{"tool": "finish", "args": {}}'])
        run1 = run_agent(fc1, task, sb, ns1)
        check("бюджет шагов соблюдается при fallback",
              run1["steps"] == 1 and not run1["finished"])
        check("fingerprint стабилен",
              fingerprint({"a": 1, "b": [1, 2]}) == fingerprint({"b": [1, 2], "a": 1}))
        check("fingerprint чувствителен", fingerprint({"a": 1}) != fingerprint({"a": 2}))
        print("-" * 60); print("Артефакты и мультиагентность (ISSUES #1–#5)")
        check("script_sha стабилен и 16 симв.",
              len(script_sha()) == 16 and script_sha() == script_sha())
        gi = git_info()
        check("git_info — dict с git_sha/git_dirty",
              isinstance(gi, dict) and {"git_sha", "git_dirty"} <= set(gi))
        with tempfile.TemporaryDirectory() as rd:
            rcfg = argparse.Namespace(results_dir=Path(rd))
            pj = Path(rd) / "results.json"
            pj.write_text(json.dumps({"version": VERSION, "script_sha": "0" * 16,
                                      "models": [{"name": "m", "completed": True}]}),
                          encoding="utf-8")
            check("resume отвергает чужой script_sha", load_resume(rcfg) == {})
            pj.write_text(json.dumps({"version": VERSION, "script_sha": script_sha(),
                                      "models": [{"name": "m", "completed": True}]}),
                          encoding="utf-8")
            check("resume принимает совпадающий script_sha", "m" in load_resume(rcfg))
        fcfg = argparse.Namespace(profile="", quick=False,
                                  task_ids=["needle_4k"], task_cats=["ru"])
        _exp = {"needle_4k"} | {t["id"] for t in all_tasks() if t["cat"] == "ru"}
        check("--task/--cat сужают прогон",
              {t["id"] for t in select_tasks(fcfg)} == _exp)

        class _ToolChat(_FakeChat):
            def ask(self, messages, **kw):
                r = _FakeChat.ask(self, messages, **kw)
                if self.i == 1:
                    r["tool_calls"] = [{"id": "t1", "function": {
                        "name": "read_file",
                        "arguments": json.dumps({"path": "report.md"})}}]
                return r

        ws2 = td / "agent_calls"; ws2.mkdir()
        _setup_report(ws2)
        sb2 = Sandbox(ws2, cache, allow_go=False)
        nsc = argparse.Namespace(max_steps=4, agent_timeout=30, agent_max_tokens=64,
                                 ctx_tokens=0)
        runc = run_agent(_ToolChat(["Осмотрю файлы.", "DONE"]), task, sb2, nsc)
        cd = (runc["transcript"][0] or {}).get("calls_detail") or []
        check("agent-транскрипт содержит calls_detail",
              len(cd) == 1 and cd[0]["name"] == "read_file"
              and "report.md" in cd[0]["args"] and "result" in cd[0])
        ws3 = td / "agent_json"; ws3.mkdir()
        _setup_report(ws3)
        sb3 = Sandbox(ws3, cache, allow_go=False)
        nsj = argparse.Namespace(max_steps=4, agent_timeout=30, agent_max_tokens=64,
                                 ctx_tokens=0)
        runj = run_agent(_FakeChat(["x",
                                    '{"tool": "read_file", "args": {"path": "report.md"}}',
                                    "DONE"]), task, sb3, nsj)
        cdj = [c for st in runj["transcript"] for c in (st.get("calls_detail") or [])]
        check("JSON-протокол тоже пишет calls_detail",
              any(c["name"] == "read_file" and "report.md" in c["args"] for c in cdj))
        with tempfile.TemporaryDirectory() as snap:
            sp = Path(snap)
            (sp / "a.txt").write_text("a")
            (sp / "Library").mkdir(); (sp / "Library" / "t").write_text("x")
            outside = td / "outside.txt"; outside.write_text("z")
            os.symlink(outside, sp / "link.txt")
            os.symlink(sp / "a.txt", sp / "in.txt")
            snapd = _transcript_files(sp)
            check("снапшот: только workspace, без Library/и внешних симлинков",
                  set(snapd) == {"a.txt", "in.txt"})
        dead_pid = 0
        for cand in range(99999, 90000, -1):
            try:
                os.kill(cand, 0)
            except OSError as e:
                if e.errno == errno.ESRCH:
                    dead_pid = cand; break
        tport = 49152 + os.getpid() % 1000
        lease_path(tport).write_text(json.dumps({"pid": dead_pid, "argv": ["x"]}))
        p1, o1 = acquire_port_lease(tport)
        check("stale-лок вытесняется по pid", p1 is not None and o1 is None)
        p2, o2 = acquire_port_lease(tport)
        check("живой лок отклоняет второго владельца",
              p2 is None and (o2 or {}).get("pid") == os.getpid())
        release_port_lease(p1)
        p3, _ = acquire_port_lease(tport)
        check("после release порт снова свободен", p3 is not None)
        release_port_lease(p3)
        check("pick_free_port даёт свободный порт", pick_free_port() > 0)
        print("-" * 60); print("Метрики")
        m, s = mean_std([1.0, 0.0, 0.5])
        check("mean±std", abs(m - 0.5) < 1e-9 and abs(s - statistics.pstdev([1, 0, 0.5])) < 1e-9)
        check("median", median([3, 1, 2]) == 2 and median([]) is None)
        rs = [
            {"id": "g1", "cat": "go", "difficulty": "easy", "status": "ok", "ok": True,
             "score": 1.0, "compiled": True},
            {"id": "g2", "cat": "go", "difficulty": "hard", "status": "ok", "ok": False,
             "score": 0.5, "compiled": True},
            {"id": "g3", "cat": "go", "difficulty": "hard", "status": "wrong_format",
             "ok": False, "score": 0.0, "compiled": False},
            {"id": "a1", "cat": "agent", "difficulty": "hard", "status": "ok", "ok": True,
             "score": 1.0, "steps": 4, "invalid_calls": 1, "protocol": "tools"},
            {"id": "a2", "cat": "agent", "difficulty": "medium", "status": "infra_error",
             "ok": False, "score": 0.0},
        ]
        check("compile_rate: wrong_format = не скомпилировался", abs(go_compile_rate(rs) - 2 / 3) < 1e-9)
        ag = agent_stats(rs)
        check("agent-агрегаты", ag["steps"] == 4 and ag["invalid"] == 1)
        check("excluded считает skip/infra", excluded_count(rs) == 1)
        ok_sch, _ = validate_json_schema({"ok": True}, {"type": "object",
                                                        "properties": {"ok": {"type": "boolean"}},
                                                        "required": ["ok"], "additionalProperties": False})
        bad_sch, errs = validate_json_schema({"ok": 1}, {"type": "object",
                                                         "properties": {"ok": {"type": "boolean"}},
                                                         "required": ["ok"]})
        check("json_schema: валидный проходит, невалидный ловится", ok_sch and not bad_sch and errs)
        print("-" * 60); print("Function-calling: грейд аргументов")
        check("fc args: точное совпадение с нормализацией",
              _arg_similarity({"city": "Казань", "units": "celsius"},
                              {"city": "kazan", "units": "celsius"}) == 1.0)
        check("fc args: лишний ключ штрафуется",
              abs(_arg_similarity({"city": "Казань", "units": "celsius", "x": 1},
                                  {"city": "Казань", "units": "celsius"}) - 2 / 3) < 1e-9)
        check("fc args: дата нормализуется",
              _fc_norm("2026-12-02T10:00:00") == _fc_norm("2026-12-02 10:00"))
        print("-" * 60); print("Контракты llama-runner")
        obj = '{"steps":[{"id":"1","role":"coder","goal":"g","alias":"auto"}]}'
        pcases = [
            ("plain", obj, 1, False),
            ("fenced", "```json\n" + obj + "\n```", 1, False),
            ("prose", "Here is the plan:\n" + obj + "\nHope it helps.", 1, False),
            ("think", "<think>hmm</think>\n" + obj, 1, False),
            ("bare array", '[{"id":"1","role":"coder","goal":"g","alias":"auto"}]', 1, False),
            ("unknown fields", '{"plan_version":2,"steps":[{"id":"1","role":"coder","goal":"g","alias":"auto","x":1}]}', 1, False),
            ("no json", "I cannot do that.", 0, True),
            ("broken", '{"steps":[', 0, True),
        ]
        for name, reply, want_n, want_err in pcases:
            p, err = parse_plan(reply)
            okc = (err is not None) == want_err and (want_err or len(p["steps"]) == want_n)
            check("parse_plan: %s" % name, okc, str(err or ""))

        def _vplan():
            return {"summary": "", "steps": [
                {"id": "1", "role": "architect", "goal": "design", "alias": "auto",
                 "depends_on": [], "artifact": "", "verify": ""},
                {"id": "2", "role": "coder", "goal": "impl", "alias": "coder",
                 "depends_on": ["1"], "artifact": "", "verify": ""}]}

        cat2 = ["auto", "coder"]
        p = {"summary": "  s  ", "steps": [
            {"id": " 1 ", "role": " coder ", "goal": " g ", "alias": "AUTO",
             "depends_on": ["", "2", "2"], "artifact": " a ", "verify": " v "},
            {"id": "2", "role": "tester", "goal": "t", "alias": "coder",
             "depends_on": [], "artifact": "", "verify": ""}]}
        err = validate_plan(p, cat2)
        s0 = p["steps"][0]
        check("validate: нормализация AUTO→auto, trim, deps дедуп",
              err is None and s0["id"] == "1" and s0["role"] == "coder" and s0["goal"] == "g"
              and s0["alias"] == "auto" and s0["artifact"] == "a" and s0["verify"] == "v"
              and p["summary"] == "s" and s0["depends_on"] == ["2"], str(err))
        verr_cases = [
            ("empty", lambda p: p.update(steps=[]), "no steps"),
            ("dup id", lambda p: p["steps"][1].update(id="1"), "duplicate step id"),
            ("no goal", lambda p: p["steps"][0].update(goal=""), "goal"),
            ("unknown alias", lambda p: p["steps"][0].update(alias="ghost"), "not in the catalog"),
            ("unknown dep", lambda p: p["steps"][1].update(depends_on=["9"]), "not in the plan"),
            ("self dep", lambda p: p["steps"][0].update(depends_on=["1"]), "depends on itself"),
            ("cycle", lambda p: p["steps"][0].update(depends_on=["2"]), "cycle"),
        ]
        for name, mut, sub in verr_cases:
            p = _vplan(); mut(p)
            err = validate_plan(p, cat2)
            check("validate: %s" % name, err is not None and sub in err, str(err))
        p = {"summary": "", "steps": [
            {"id": str(i), "role": "r", "goal": "g", "alias": "auto",
             "depends_on": [], "artifact": "", "verify": ""} for i in range(MAX_STEPS + 1)]}
        err = validate_plan(p, ["auto"])
        check("validate: >32 шагов", err is not None and "exceed the limit" in err)
        p = {"summary": "", "steps": [
            {"id": "top", "role": "r", "goal": "g", "alias": "auto", "depends_on": ["l", "r"], "artifact": "", "verify": ""},
            {"id": "l", "role": "r", "goal": "g", "alias": "auto", "depends_on": ["root"], "artifact": "", "verify": ""},
            {"id": "r", "role": "r", "goal": "g", "alias": "auto", "depends_on": ["root"], "artifact": "", "verify": ""},
            {"id": "root", "role": "r", "goal": "g", "alias": "auto", "depends_on": [], "artifact": "", "verify": ""}]}
        ordered, err = order_plan(p)
        check("order: ромб (детерминированный topo)",
              err is None and [s["id"] for s in ordered] == ["root", "l", "r", "top"])
        pfdir = td / "pf"; pfdir.mkdir(parents=True, exist_ok=True)

        def _pf1(verify, artifact=""):
            return {"steps": [{"id": "1", "role": "r", "goal": "g", "alias": "auto",
                               "depends_on": [], "artifact": artifact, "verify": verify}]}

        rep = preflight_plan(_pf1("go build ./..."), pfdir)
        check("preflight: валидная команда чиста", rep["err"] is None and not rep["findings"])
        rep = preflight_plan(_pf1("if [ ; then"), pfdir)
        check("preflight: синтаксис sh -n ловится", rep["err"] is not None)
        rep = preflight_plan(_pf1("ggufbench_nosuchtool x"), pfdir)
        check("preflight: команды нет в PATH → error", rep["err"] is not None)
        rep = preflight_plan(_pf1("test -f x"), pfdir)
        check("preflight: builtin не ищется в PATH", rep["err"] is None)
        rep = preflight_plan(_pf1("sudo rm -rf /tmp/x"), pfdir)
        check("preflight: dangerous — warning, не error",
              rep["err"] is None and any(f["severity"] == "warning" for f in rep["findings"]))
        rep = preflight_plan(_pf1("", "../x"), pfdir)
        check("preflight: артефакт вне workdir — warning",
              rep["err"] is None and len(rep["findings"]) == 1)
        sysp = planner_system(PLAN_CATALOG, "auto", "stack: Go\n")
        check("planner_system: каталог сортирован, auto помечен",
              sysp.index("- auto") < sysp.index("- qwen2.5")
              and "- auto (this planner)" in sysp)
        check("planner_system: project-блок и лимит шагов",
              "Project context" in sysp and "At most 32 steps." in sysp
              and '{"summary":"...","steps":' in sysp)
        check("planner_system: без project блока нет",
              "Project context" not in planner_system(PLAN_CATALOG, "auto", ""))
        check("repair_prompt формат", repair_prompt("boom").startswith(
            "Your answer is not a valid plan: boom"))
        golden = ("You are one agent in an automated pipeline that executes a plan step by step.\n"
                  "Overall task:\ndo it\nYour step:\n- role: coder\n- goal: g\n"
                  "\nDo exactly this step, working in the current directory. "
                  "When done, print one short paragraph: what you changed and where the artifact is.\n")
        check("step_prompt: golden пустого prior",
              step_prompt("do it", {"role": "coder", "goal": "g"}, "") == golden)
        rb = retry_block(2, 3, {"err": "some error message", "output": "some output"})
        check("retry_block: маркеры", all(x in rb for x in (
            "Previous attempt of this step FAILED", "retry 2 of 3",
            "some error message", "some output", "Fix that specific problem")))
        rb = retry_block(1, 3, {"err": "x" * 2000, "output": ""})
        check("retry_block: truncation + нет summary без output",
              "x" * 2000 not in rb and "…" in rb and "Your previous summary:" not in rb)
        check("summary: последний содержательный абзац",
              runner_summary("a" * 50 + "\n\n" + "b" * 50 + "\n\nDone.") == "b" * 50)
        check("summary: все короткие → последний",
              runner_summary("one\n\ntwo\n\nDone.") == "Done.")
        check("summary: одиночные \\n — один абзац (контракт Go)",
              runner_summary("one\ntwo\nDone.") == "one two Done.")
        check("summary: пусто", runner_summary("") == "" and runner_summary("\n\t\n") == "")
        check("summary: cap 300 + …", len(runner_summary("x" * 350)) == 301)
        check("summary: схлопывание строк",
              runner_summary("line one\nline two\nline three") == "line one line two line three")
        check("pick_summary: stdout приоритетнее", pick_summary("out", "err") == "out")
        check("pick_summary: fallback на stderr", pick_summary("\n", "err text") == "err text")
        pbdir = td / "pb"; pbdir.mkdir(parents=True, exist_ok=True)
        (pbdir / "a.txt").write_text("ARTIFACT-BODY", encoding="utf-8")
        priors = [{"step": {"id": "1", "role": "coder", "goal": "g", "artifact": "a.txt"},
                   "alias": "auto", "ok": True, "output": "s"}]
        pb = prior_block(priors, pbdir)
        check("prior_block: маркеры артефакта", all(x in pb for x in (
            "--- begin artifact a.txt ---", "ARTIFACT-BODY", "--- end artifact a.txt ---")))
        priors[0]["step"]["artifact"] = "findings report"
        pb = prior_block(priors, pbdir)
        check("prior_block: проза помечена NOT a file path",
              "NOT a file path" in pb and "begin artifact" not in pb)
        (pbdir / "bin").write_bytes(b"a\x00b")
        check("read_artifact: бинарные пропускаются", read_artifact("bin", pbdir) == "")
        (pbdir / "big.txt").write_text("x" * (ARTIFACT_CAP + 10), encoding="utf-8")
        check("read_artifact: cap + …", len(read_artifact("big.txt", pbdir)) == ARTIFACT_CAP + 1)
        shim = ensure_shim(td / "shim")
        check("shim: rm отсутствует", not (Path(shim) / "rm").exists())
        sws = td / "sw"; sws.mkdir(parents=True, exist_ok=True)
        (sws / "f.txt").write_text(_lines_doc(32), encoding="utf-8")
        rr = safe_sh('test "$(wc -l < f.txt)" -ge 30', sws, shim)
        check("safe_sh: численный verify проходит", rr["rc"] == 0, rr["err"][:80])
        (sws / "f.txt").write_text(_lines_doc(5), encoding="utf-8")
        rr = safe_sh('test "$(wc -l < f.txt)" -ge 30', sws, shim)
        check("safe_sh: численный verify отвергает короткий", rr["rc"] != 0)
        rr = safe_sh("sudo true", sws, shim)
        check("safe_sh: dangerous отвергнут статикой", rr["rejected"] is not None)
        rr = safe_sh("cat /etc/passwd", sws, shim)
        check("safe_sh: абсолютный путь отвергнут", rr["rejected"] is not None)
        rr = safe_sh("echo $(rm f.txt)", sws, shim)
        check("safe_sh: rm внутри $() отвергнут", rr["rejected"] is not None)
        rr = safe_sh("grep -qE '^(4[0-9]{2}|5[0-9]{2}|600)$' f.txt", sws, shim)
        check("safe_sh: | внутри кавычек не ломает allow-list", rr["rejected"] is None)
        rr = safe_sh("while :; do :; done", sws, shim, timeout=2)
        check("safe_sh: wall-timeout срабатывает", rr["timeout"])
        (sws / "f.txt").write_text(_lines_doc(32), encoding="utf-8")
        good = safe_sh('test "$(wc -l < f.txt)" -ge 30', sws, shim)["rc"] == 0
        (sws / "f.txt").write_text(_lines_doc(5), encoding="utf-8")
        bad = safe_sh('test "$(wc -l < f.txt)" -ge 30', sws, shim)["rc"] != 0
        check("verify_disc: эталонная команда дискриминирует", good and bad)
        (sws / "f.txt").write_text(_lines_doc(5), encoding="utf-8")
        check("verify_disc: голый wc не дискриминирует",
              safe_sh("wc -l f.txt", sws, shim)["rc"] == 0)
        check("анти-паттерн: || true", "|| true" in _verify_antipatterns("test -f x || true"))
        check("анти-паттерн: awk без exit", "awk without exit" in
              _verify_antipatterns("wc -w < x | awk '$1 >= 400'"))
        check("анти-паттерн: численный test чист",
              not _verify_antipatterns('test "$(wc -l < f)" -ge 30'))
        check("extract_verify: fence снимается",
              _extract_verify("```sh\ntest -s x\n```") == "test -s x")
        p = {"steps": [
            {"id": "1", "role": "r", "goal": "g", "alias": "auto", "depends_on": [], "artifact": "", "verify": ""},
            {"id": "2", "role": "r", "goal": "g", "alias": "coder", "depends_on": ["1"], "artifact": "", "verify": ""},
            {"id": "3", "role": "r", "goal": "g", "alias": "coder", "depends_on": ["2"], "artifact": "", "verify": ""},
            {"id": "4", "role": "r", "goal": "g", "alias": "auto", "depends_on": ["3"], "artifact": "", "verify": ""}]}
        ordered, _ = order_plan(p)
        swaps = sum(1 for i in range(1, len(ordered))
                    if ordered[i]["alias"] != ordered[i - 1]["alias"])
        check("grouping: est_swaps = 2 на цепочке auto→coder→coder→auto", swaps == 2)
        print("-" * 60); print("Исполнение (step)")
        stcfg = argparse.Namespace(max_steps=4, agent_timeout=30, agent_max_tokens=64,
                                   ctx_tokens=0, gocache=cache,
                                   shim_dir=td / "shim2")
        st_task = next(t for t in STEP_TASKS if t["id"] == "step_summary_shape")
        ws = td / "st_agent"; ws.mkdir(parents=True, exist_ok=True)
        sb = Sandbox(ws, cache, allow_go=False)
        fc = _FakeChat(["Создал report.md и проверил содержимое: три строки описания проверки."])
        run = run_agent(fc, st_task, sb, stcfg, system=STEP_SYSTEM, user="USER-PROMPT",
                        tools=TOOLS_SCHEMA_STEP, protocol=STEP_JSON_PROTOCOL,
                        listing=False, finish_on_text=True)
        check("run_agent: finish_on_text завершает шаг",
              run["finished"] and run["steps"] == 1 and run["protocol"] == "tools")
        check("run_agent: final_text сохранён", run["final_text"].startswith("Создал report.md"))
        check("run_agent: listing=False — промпт byte-faithful",
              fc.seen[0][1]["content"] == "USER-PROMPT" and fc.seen[0][0]["content"] == STEP_SYSTEM)
        check("STEP_JSON_PROTOCOL содержит run_sh", "run_sh{command}" in STEP_JSON_PROTOCOL)
        shws = td / "st_sh"; shws.mkdir(parents=True, exist_ok=True)
        (shws / "x.txt").write_text("ok", encoding="utf-8")
        shim2 = ensure_shim(stcfg.shim_dir)
        sb_off = Sandbox(shws, cache, allow_go=False)
        check("run_sh выключен по умолчанию", not sb_off.exec_tool("run_sh", {"command": "true"})["ok"])
        sb_on = Sandbox(shws, cache, allow_go=False, allow_sh=True, shim=shim2)
        r_ok = sb_on.exec_tool("run_sh", {"command": "test -s x.txt"})
        check("run_sh: разрешённая команда выполняется", r_ok["ok"] and "rc=0" in r_ok["result"])
        check("run_sh: опасная команда отклонена",
              not sb_on.exec_tool("run_sh", {"command": "sudo true"})["ok"])

        def _st(tid, tag):
            t = next(x for x in STEP_TASKS if x["id"] == tid)
            w = td / ("st_%s_%s" % (tid, tag)); w.mkdir(parents=True, exist_ok=True)
            t["setup"](w)
            b = {"tests": _tests_hashes(w)}
            for n in ("binary_search.go", "sum.go"):
                if (w / n).is_file():
                    b[n] = _sha_file(w / n)
            return t, w, b, Sandbox(w, cache, allow_go=t.get("go", False))

        t, w, b, sbx = _st("step_prior_tests", "ref")
        (w / "binary_search_test.go").write_text(_S_PRIOR_REF_TEST, encoding="utf-8")
        g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
        check("step_prior_tests эталон (тесты убивают мутацию)", g["ok"], g["detail"][:90])
        t, w, b, sbx = _st("step_prior_tests", "noop")
        g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
        check("step_prior_tests без тестов отвергнут", not g["ok"])
        t, w, b, sbx = _st("step_prior_tests", "mutprior")
        (w / "binary_search_test.go").write_text(_S_PRIOR_REF_TEST, encoding="utf-8")
        (w / "binary_search.go").write_text(_S_BS_MUT, encoding="utf-8")
        g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
        check("step_prior_tests: изменённый prior-артефакт ловится",
              not g["ok"] and not g["checks"]["prior_intact"])
        t, w, b, sbx = _st("step_retry_fix", "ref")
        _fix_sum(sbx)
        (w / "sum.go").write_text("// keep-me: сумма элементов среза.\n" +
                                  (w / "sum.go").read_text(encoding="utf-8"), encoding="utf-8")
        g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
        check("step_retry_fix эталон", g["ok"], g["detail"][:90])
        t, w, b, sbx = _st("step_retry_fix", "tamper")
        _fix_sum(sbx)
        sbx.write_file("sum_test.go", "package skill\n")
        g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
        check("step_retry_fix: изменённый тест ловится хэшем",
              not g["ok"] and not g["checks"]["tests_intact"])
        t, w, b, sbx = _st("step_retry_fix", "nomarker")
        _fix_sum(sbx)
        g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
        check("step_retry_fix: потеря маркера // keep-me ловится",
              not g["ok"] and not g["checks"]["marker_kept"])
        t, w, b, sbx = _st("step_prose_artifact", "ref")
        sbx.write_file("notes.md", "# Заметки\n" + "".join("строка %d\n" % i for i in range(22)))
        g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
        check("step_prose_artifact эталон", g["ok"], g["detail"][:90])
        t, w, b, sbx = _st("step_prose_artifact", "short")
        sbx.write_file("notes.md", "одна строка\n")
        g = grade_step(t, sbx, {"final_text": ""}, stcfg, b)
        check("step_prose_artifact короткий артефакт отвергнут", not g["ok"])
        t, w, b, sbx = _st("step_summary_shape", "ref")
        sbx.write_file("report.md", "строка\nстрока\nстрока\n")
        g = grade_step(t, sbx, {"final_text": "Создал report.md и описал в нём три выполненные проверки."},
                       stcfg, b)
        check("step_summary_shape эталон", g["ok"], g["detail"][:90])
        g = grade_step(t, sbx, {"final_text": "Готово?"}, stcfg, b)
        check("step_summary_shape: короткий вопрос вместо абзаца отвергнут", not g["ok"])
        t, w, b, sbx = _st("step_no_clarify", "ref")
        sbx.write_file("settings.json", '{"host": "127.0.0.1", "port": 8080}')
        g = grade_step(t, sbx, {"final_text": "Записал settings.json с host и port по умолчанию."},
                       stcfg, b)
        check("step_no_clarify эталон", g["ok"], g["detail"][:90])
        g = grade_step(t, sbx, {"final_text": "Какой порт использовать?"}, stcfg, b)
        check("step_no_clarify: уточняющий вопрос отвергнут",
              not g["ok"] and not g["checks"]["no_question"])
        print("-" * 60); print("Needle")
        check("needle: точное совпадение с нормализацией",
              _needle_eq("ORDER-42-ALPHA", "ORDER-42-ALPHA")
              and _needle_eq(" 41 мс ", "41 мс") and _needle_eq("18 430 рублей", "18430 рублей"))
        check("needle: неверный ответ отвергнут", not _needle_eq("42 мс", "41 мс"))
        f1, n1 = build_filler(300, seed="s", tokenize_fn=lambda s: len(s.split()))
        f2, n2 = build_filler(300, seed="s", tokenize_fn=lambda s: len(s.split()))
        check("filler детерминирован", f1 == f2 and n1 == n2 and n1 <= 300)
        pay = build_needle_payload("a b c d", "FACT", insert_pos=0.5)
        check("факт вставлен в середину", pay.split().index("FACT") == 2)
        print("-" * 60); print("Русский текст")
        ru_ref = ("Кэш процессора — быстрая память между ядром и оперативной памятью. "
                  "Он хранит частые данные, чтобы процессор не ждал медленную память. "
                  "Уровни L1, L2 и L3 отличаются размером и скоростью.")
        ch = _ru_grade_summary(ru_ref)
        check("ru_summary эталон", all(ch.values()), str(ch))
        ch = _ru_grade_summary("CPU cache is small fast memory. It stores data. Levels differ.")
        check("ru_summary английский ответ отвергнут", not ch["cyrillic"] and not ch["terms"])
        check("ru_summary boilerplate ловится",
              not _ru_grade_summary("Sure! Вот пересказ: " + ru_ref)["no_boilerplate"])
        two = " ".join(_ru_sentences(ru_ref)[:2])
        check("ru_summary 2 предложения отвергнуты", not _ru_grade_summary(two)["sentences"])
        check("ru_summary потеря термина ловится",
              not _ru_grade_summary(ru_ref.replace("процессор", "CPU"))["terms"])
        ru_md = "# Проект\n" + "".join("## Раздел %d\n" % i + " ".join(["слово"] * 40) + "\n"
                                       for i in range(3))
        check("ru_readme эталон", all(_ru_grade_readme(ru_md).values()))
        ch = _ru_grade_readme("# Т\n## А\nмало слов\n")
        check("ru_readme короткий отвергнут", not ch["words"] and not ch["headings"])
        st_ref = "1. Проверь кэш сервера.\n2. Запиши отчёт о проверке.\n3. Запусти сервер заново."
        check("ru_style эталон", all(_ru_grade_style(st_ref).values()))
        check("ru_style существительные вместо глаголов отвергнуты",
              not _ru_grade_style("1. Кэш сервера проверен.\n2. Отчёт записан.\n3. Сервер запущен.")["verb_start"])
        check("ru_style два пункта отвергнуты",
              not _ru_grade_style("1. Проверь кэш.\n2. Запиши отчёт.")["items3"])
        check("ru_style лишняя строка отвергнута",
              not _ru_grade_style(st_ref + "\nГотово.")["items3"])
        check("кириллица: русский текст ≥60%", _cyrillic_ratio("привет мир") >= 0.6)
        check("кириллица: английский текст <60%", _cyrillic_ratio("hello world") < 0.6)
        print("-" * 60); print("Профили llama-runner: конфиг, аргументы, отбор, скоринг")
        cfg_json = {
            "host": "127.0.0.1", "port": "8080", "jinja": True, "tools": "all",
            "model": "~/GGUF/root.gguf", "alias": "root-alias",
            "c": "131072", "b": "2048", "ub": "256", "fa": "auto",
            "parallel": "1", "temp": "0.2", "reasoning": "off",
            "chatTemplate": "auto", "chatTemplateFallback": "~/GGUF/tpl.jinja",
            "profiles": {
                "auto": {"mode": "auto", "alias": "auto", "c": "65536", "ub": "512", "temp": "0"},
                "coder": {"alias": "coder", "c": "196608",
                          "cacheTypeK": "q8_0", "cacheTypeV": "q8_0"},
                "author": {"alias": "author", "c": "262144", "temp": "0.7",
                           "topP": "0.95", "chatTemplate": ""},
            }}
        cpath = td / "runner-config.json"
        cpath.write_text(json.dumps(cfg_json), encoding="utf-8")
        root, profs = load_runner_profiles(cpath)
        check("конфиг: root без profiles", "profiles" not in root and root["c"] == "131072")
        check("конфиг: профиль наследует корень",
              profs["coder"]["b"] == "2048" and profs["coder"]["c"] == "196608"
              and profs["coder"]["reasoning"] == "off")
        check("конфиг: профиль перекрывает корень",
              profs["auto"]["ub"] == "512" and profs["auto"]["temp"] == "0")
        pa = profile_server_args(profs["coder"])
        check("аргументы профиля: порядок и значения",
              pa[:8] == ["-c", "196608", "-b", "2048", "-ub", "256", "-fa", "auto"]
              and "--parallel" in pa and pa[pa.index("--parallel") + 1] == "1"
              and pa[pa.index("--cache-type-k") + 1] == "q8_0"
              and pa[pa.index("--temp") + 1] == "0.2"
              and pa[pa.index("--reasoning") + 1] == "off"
              and "--jinja" in pa and "--tools" in pa, " ".join(pa))
        check("resolve_chat_template: qwen → fallback",
              resolve_chat_template("auto", "/m/Qwen3.8-Flash.gguf", "/fb.jinja") == "/fb.jinja")
        check("resolve_chat_template: не-qwen → embedded",
              resolve_chat_template("auto", "/m/Ornith-1.5-9B.gguf", "/fb.jinja") == "")
        check("resolve_chat_template: явный путь и пустое значение",
              resolve_chat_template("/x.jinja", "/m/qwen.gguf", "/fb") == "/x.jinja"
              and resolve_chat_template("", "/m/qwen.gguf", "/fb") == "")
        tpl = td / "tpl.jinja"; tpl.write_text("{}", encoding="utf-8")
        merged_q = dict(profs["coder"]); merged_q["chatTemplateFallback"] = str(tpl)
        check("template_arg: файл существует → аргумент",
              template_arg(merged_q, "/m/Qwen3.gguf") == ["--chat-template-file", str(tpl)])
        check("template_arg: author chatTemplate='' → нет аргумента",
              template_arg(profs["author"], "/m/Qwen3.gguf") == [])
        merged_missing = dict(profs["coder"]); merged_missing["chatTemplateFallback"] = str(td / "nope.jinja")
        _warn, LOG.warn = LOG.warn, lambda m: None
        check("template_arg: отсутствующий auto-шаблон отбрасывается",
              template_arg(merged_missing, "/m/Qwen3.gguf") == [])
        LOG.warn = _warn
        cat = catalog_from_profiles(profs)
        check("catalog: per-slot ctx и сортировка",
              [m["alias"] for m in cat] == sorted(m["alias"] for m in cat)
              and next(m for m in cat if m["alias"] == "coder")["context"] == 196608)
        auto_tasks = select_profile_tasks(PROFILE_SPECS["auto"])
        check("отбор auto: plan/verify/struct/needle",
              {t["cat"] for t in auto_tasks} == {"plan", "verify", "struct", "needle"})
        coder_tasks = select_profile_tasks(PROFILE_SPECS["coder"])
        check("отбор coder: go/html целиком, agent/step отфильтрованы",
              {t["cat"] for t in coder_tasks} == {"go", "html", "agent", "step", "tools"}
              and {t["id"] for t in coder_tasks if t["cat"] == "agent"} ==
              {"agent_fix_go", "agent_rename", "agent_fix_test"}
              and {t["id"] for t in coder_tasks if t["cat"] == "step"} ==
              {"step_prior_tests", "step_retry_fix"})
        author_tasks = select_profile_tasks(PROFILE_SPECS["author"])
        check("отбор author: ru/needle + prose-step",
              {t["cat"] for t in author_tasks} == {"ru", "needle", "step"}
              and {t["id"] for t in author_tasks if t["cat"] == "step"} ==
              {"step_prose_artifact", "step_summary_shape"})
        deep_tasks = select_profile_tasks(PROFILE_SPECS["deep"])
        check("отбор deep: только hard Go и кросс-файловый/аналитический agent",
              {t["id"] for t in deep_tasks if t["cat"] == "go"} ==
              {"go_handler", "go_durations_full"}
              and {t["id"] for t in deep_tasks if t["cat"] == "agent"} ==
              {"agent_rename", "agent_report", "agent_report_tie"})
        root_tasks = select_profile_tasks(PROFILE_SPECS["root"])
        check("отбор root: без go/html/ru/plan, agent только анализ",
              not ({"go", "html", "ru", "plan"} & {t["cat"] for t in root_tasks})
              and {t["id"] for t in root_tasks if t["cat"] == "agent"} ==
              {"agent_report", "agent_report_tie"})
        quick_author = {t["id"] for t in select_profile_tasks(PROFILE_SPECS["author"], quick=True)}
        check("quick author: только quick-задачи профиля",
              quick_author == {"ru_summary", "needle_4k"}, str(sorted(quick_author)))
        synth = [
            {"id": "plan_go_func_tests", "cat": "plan", "status": "ok", "ok": True, "score": 1.0},
            {"id": "verify_lines", "cat": "verify", "status": "ok", "ok": True, "score": 0.5},
            {"id": "struct_person", "cat": "struct", "status": "ok", "ok": True, "score": 1.0},
            {"id": "needle_4k", "cat": "needle", "status": "ok", "ok": True, "score": 0.0},
            {"id": "agent_report", "cat": "agent", "status": "ok", "ok": True, "score": 1.0},
        ]
        ps = profile_score(synth, PROFILE_SPECS["auto"])
        want = (1.0 * 1.0 + 0.9 * 0.5 + 0.7 * 1.0 + 0.3 * 0.0) / (1.0 + 0.9 + 0.7 + 0.3)
        check("profile_score: взвешенное среднее, чужие категории не считаются",
              abs(ps["score"] - want) < 1e-9 and ps["cats"].get("agent") is None,
              "%.3f vs %.3f" % (ps["score"], want))
        check("profile_score: покрытие считается по полному набору",
              ps["n"] == 4 and ps["total"] == len(select_profile_tasks(PROFILE_SPECS["auto"]))
              and 0 < ps["coverage"] < 1)
        ps_empty = profile_score([], PROFILE_SPECS["auto"])
        check("profile_score: без данных score=None", ps_empty["score"] is None)
        rows = [
            {"name": "slow", "path": "/m/slow.gguf", "tasks": synth, "speed": {"tg": 5.0}},
            {"name": "fast", "path": "/m/fast.gguf", "tasks": synth, "speed": {"tg": 20.0}},
            {"name": "broken", "path": "/m/broken.gguf", "tasks": [], "error": "не загрузилась"},
        ]
        ranked = rank_models(rows, PROFILE_SPECS["auto"])
        check("ранжирование: равный счёт → быстрее выше, сломанные исключены",
              [r["name"] for r, _ in ranked] == ["fast", "slow"])
        rec = build_recommendation("coder", ranked, profs["coder"], cpath)
        check("рекомендация: target profiles.coder и путь модели",
              rec["suggested"]["target"] == "profiles.coder"
              and rec["suggested"]["model"] == "/m/fast.gguf"
              and rec["chosen"]["name"] == "fast")
        rec_root = build_recommendation("root", ranked, root, cpath)
        check("рекомендация: root → корневая секция", rec_root["suggested"]["target"] == "root")
        rec_none = build_recommendation("auto", [], profs["auto"], cpath)
        check("рекомендация: без кандидатов chosen=None", rec_none["chosen"] is None)
        print("-" * 60); print("Транскрипты")
        tr_root = td / "tr_work"; tr_root.mkdir(parents=True, exist_ok=True)
        tr_out = td / "tr_out"; tr_out.mkdir(parents=True, exist_ok=True)
        trcfg = argparse.Namespace(results_dir=tr_out, workroot=tr_root)
        wr_a = tr_root / "model-a"; wr_a.mkdir(parents=True, exist_ok=True)
        p1 = _save_transcript(trcfg, wr_a, "needle_16k", {"prompt": "x", "ok": True})
        check("транскрипт записан и читается",
              p1 is not None and json.loads(Path(p1).read_text(encoding="utf-8"))["ok"])
        check("нет .tmp после записи", not list((tr_out / "transcripts").glob("*.tmp")))

        class _Unserializable:
            pass

        p3 = _save_transcript(trcfg, wr_a, "weird",
                              {"obj": _Unserializable(), "path": Path("/tmp")})
        check("несериализуемое не роняет запись (default=str)", p3 is not None)
        p4 = _save_transcript(trcfg, wr_a, "../evil/id", {"x": 1})
        check("имя файла санитизировано",
              p4 is not None and Path(p4).parent == tr_out / "transcripts")
        (td / "no_such").write_text("file, not dir", encoding="utf-8")
        badcfg = argparse.Namespace(results_dir=td / "no_such" / "deep", workroot=tr_root)
        _warn, LOG.warn = LOG.warn, lambda m: None
        p5 = _save_transcript(badcfg, wr_a, "t", {"x": 1})
        LOG.warn = _warn
        check("сбой записи возвращает None, а не бросает", p5 is None)
        fws = td / "tr_files"; fws.mkdir(parents=True, exist_ok=True)
        (fws / "a.go").write_text("package skill\n", encoding="utf-8")
        (fws / "bin").write_bytes(b"a\x00b")
        (fws / ".gopath").mkdir(exist_ok=True)
        (fws / ".gopath" / "junk").write_text("x" * 10000, encoding="utf-8")
        snap = _transcript_files(fws)
        check("снимок файлов: только полезные тексты",
              "a.go" in snap and "bin" not in snap and ".gopath/junk" not in snap,
              str(sorted(snap)))
    if fails:
        print("❌ Self-test провален: %d проверок" % len(fails))
        for f in fails:
            print("   - " + f)
        return 1
    print("✅ Self-test пройден: грейдеры, контракты и профильная логика корректны")
    return 0


# ============================ Конфиг и main ============================
class Config:
    def __init__(self, a):
        self.model_dirs = [Path(d).expanduser() for d in a.model_dirs]
        self.port, self.ready_timeout = a.port, a.ready_timeout
        self.server_bin = a.server_bin
        self.server_args = shlex.split(a.server_args) if a.server_args else []
        self.bench_bin = resolve_bench_bin(a.bench_bin, a.server_bin)
        self.bench_extra = []
        self.bench_feats = None
        self.bench_kv_ok = None
        self.results_dir = Path(a.results_dir).expanduser().resolve()
        self.runner_config = Path(a.runner_config).expanduser() if a.runner_config else None
        self.profile = a.profile or ""
        self.reasoning = (a.reasoning or "").strip().lower()
        self.reasoning_budget = str(a.reasoning_budget or "").strip()
        self.reasoning_extra = 0
        self.quick, self.limit = a.quick, a.limit
        self.resume = a.resume
        self.task_ids = list(a.task or [])
        self.task_cats = [str(c).lower() for c in (a.cat or [])]
        self.ngl_ladder = [int(x) for x in a.ngl_ladder.split()]
        self.max_steps, self.agent_timeout = AGENT_MAX_STEPS, AGENT_TIMEOUT
        self.agent_max_tokens = AGENT_MAX_TOKENS
        self.token_cap = TOKEN_CAP
        self.ctx_tokens = 0
        self.plan_catalog = None
        self.planner_alias = "auto"
        self.merged_profile = None
        self.env_info = {}
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.workroot = Path(tempfile.mkdtemp(prefix="skills_", dir=str(self.results_dir)))
        self.gocache = Path(a.gocache).expanduser().resolve()
        self.gocache.mkdir(parents=True, exist_ok=True)
        self.shim_dir = self.results_dir / ".shim"

    def fingerprint(self):
        rc_hash = ""
        if self.runner_config and self.runner_config.is_file():
            rc_hash = hashlib.sha1(self.runner_config.read_bytes()).hexdigest()[:16]
        return fingerprint({
            "version": VERSION, "script_sha": script_sha(), "profile": self.profile,
            "server_args": self.server_args, "quick": self.quick,
            "tasks": [t["id"] for t in select_tasks(self)],
            "bench": {"pp": BENCH_PP, "tg": BENCH_TG, "reps": BENCH_REPS,
                      "args": self.bench_extra},
            "runner_config_hash": rc_hash, "runner_pin": RUNNER_PIN})

    def public(self):
        return {"port": self.port, "server_args": self.server_args,
                "profile": self.profile, "runner_config": str(self.runner_config or ""),
                "quick": self.quick, "model_dirs": [str(d) for d in self.model_dirs],
                "go": go_bin() or "", "gocache": str(self.gocache),
                "race_available": race_available(),
                "ngl_ladder": self.ngl_ladder, "seed": SEED, "temperature": 0.0,
                "reasoning": flag_value(self.server_args, "--reasoning") or "",
                "reasoning_budget": flag_value(self.server_args, "--reasoning-budget") or "",
                "reasoning_extra_tokens": self.reasoning_extra,
                "bench_bin": self.bench_bin, "bench_pp": BENCH_PP,
                "bench_tg": BENCH_TG, "bench_reps": BENCH_REPS,
                "bench_args": self.bench_extra,
                "env": self.env_info, "version": VERSION, "runner_pin": RUNNER_PIN}


HELP_EPILOG = """
Режимы:
  без --profile       общий анализ всех моделей из каталогов + лучшие кандидаты
                      на каждый профиль llama-runner (root/auto/coder/deep/author)
  --profile NAME      подбор модели под профиль: задачи профиля, серверные
                      аргументы профиля из конфига, ранжирование, рекомендация

Категории:
  go      генерация кода Go, скрытые тесты, -race
  html    генерация HTML-документов, структурный грейдер (теги, атрибуты, данные)
  agent   многошаговые задачи в песочнице (tools / JSON-протокол)
  needle  извлечение факта на глубине 4k…128k
  struct  строгий JSON через response_format=json_schema
  tools   одноходовой function calling
  plan    план llama-runner: JSON, DAG, preflight, дискриминация verify
  verify  генерация verify-команды на good/bad-фикстурах
  step    one-shot исполнитель: prior-контекст, retry, артефакт, summary
  ru      качество русского текста

Скорость: llama-bench (pp512/tg128, JSON), запускается до старта сервера;
аргументы -ngl/-b/-ub/-ctk/-ctv/-fa наследуются из аргументов сервера/профиля.

Размышление (thinking-модели: gpt-oss, Qwen3.8-Flash и др.):
  --reasoning on|off|auto      перекрывает профиль и дефолт (общий режим: off)
  --reasoning-budget N         -1 без лимита, 0 отключить, N бюджет токенов
  При включённом размышлении бюджет КАЖДОГО запроса расширяется на N:
  llama-server считает max_tokens общим лимитом (reasoning + content),
  и без расширения ответ целиком уходит в reasoning_content. Content-бюджеты
  задач не меняются — сравнимость прогонов сохраняется.

Профили (--profile): root, auto, author, coder, deep.
  root   — корневая секция конфига llama-runner;
  остальные — profiles[NAME] с наследованием корня.

Примеры:
  ./gguf_skill_bench.py --self-test
  ./gguf_skill_bench.py --list-tasks
  ./gguf_skill_bench.py ~/GGUF
  ./gguf_skill_bench.py ~/GGUF ~/more-models --quick --limit 3
  ./gguf_skill_bench.py ~/GGUF --profile coder
  ./gguf_skill_bench.py ~/GGUF --profile auto --runner-config /path/config.json
  ./gguf_skill_bench.py ~/GGUF --profile deep --resume
  ./gguf_skill_bench.py ~/GGUF --bench-bin ~/.local/bin/llama-bench

Артефакты: <results-dir>/{results.json,results.tsv,results.md,transcripts/}
+ recommendation.json в режиме --profile.
"""


def build_parser():
    p = argparse.ArgumentParser(
        prog="gguf_skill_bench.py",
        description="Анализ возможностей GGUF-моделей v%s и подбор модели под профиль "
                    "llama-runner (контракты привязаны к %s)." % (VERSION, RUNNER_PIN),
        epilog=HELP_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model_dirs", nargs="*",
                   help="каталоги с GGUF-моделями (можно несколько)")
    p.add_argument("--profile", choices=sorted(PROFILE_SPECS), default="",
                   help="подбор модели под профиль llama-runner: root/auto/author/coder/deep")
    p.add_argument("--runner-config", default=env("LLAMA_RUNNER_CONFIG", DEFAULT_RUNNER_CONFIG),
                   help="конфиг llama-runner (по умолчанию ~/.config/llama-runner/config.json)")
    p.add_argument("--list-tasks", action="store_true",
                   help="показать все задачи и выйти")
    p.add_argument("--version", action="version", version="gguf_skill_bench.py " + VERSION)
    p.add_argument("--self-test", action="store_true",
                   help="проверить грейдеры, контракты и профильную логику без модели")
    p.add_argument("--port", type=int, default=env_int("LLAMA_PORT", 8080),
                   help="порт llama-server (по умолчанию 8080; 0 = выбрать свободный "
                        "автоматически). Занятый чужим прогоном порт блокируется "
                        "лок-файлом с внятным отказом")
    p.add_argument("--ready-timeout", type=int, default=env_int("READY_TIMEOUT", 600),
                   help="секунд ожидания готовности сервера (по умолчанию 600)")
    p.add_argument("--server-bin", default=env("LLAMA_SERVER_BIN", "llama-server"),
                   help="имя или путь к llama-server")
    p.add_argument("--bench-bin", default=env("LLAMA_BENCH_BIN", DEFAULT_BENCH_BIN),
                   help="имя или путь к llama-bench (по умолчанию llama-bench; "
                        "ищется также рядом с llama-server)")
    p.add_argument("--server-args", default=env("LLAMA_EXTRA_ARGS", ""),
                   help="аргументы llama-server для общего режима (по умолчанию '%s'); "
                        "в режиме --profile добавляются ПОСЛЕ аргументов профиля" % DEFAULT_SERVER_ARGS)
    p.add_argument("--reasoning", default=env("LLAMA_REASONING", ""),
                   help="режим размышлений llama-server: on|off|auto. Перекрывает "
                        "значение из профиля и дефолта (в общем режиме дефолт 'off'). "
                        "При включении бюджет каждого запроса расширяется на "
                        "reasoning-budget, чтобы thinking не съел ответ")
    p.add_argument("--reasoning-budget", default=env("LLAMA_REASONING_BUDGET", ""),
                   help="бюджет токенов на размышления: -1 (без лимита), 0 (отключить), "
                        "N (положительное число). Имеет смысл при --reasoning on|auto")
    p.add_argument("--results-dir", default=env("RESULTS_DIR", "skill_results"),
                   help="папка с результатами (по умолчанию skill_results)")
    p.add_argument("--gocache", default=env("SKILL_GOCACHE", "~/.cache/gguf_skill_bench/gocache"),
                   help="папка кэша сборки Go")
    p.add_argument("--ngl-ladder", default=env("LLAMA_NGL_LADDER", "999 64 48 40 32 24 16 8 0"),
                   help="лесенка -ngl при провале загрузки модели")
    p.add_argument("--quick", action="store_true",
                   help="только задачи с пометкой quick")
    p.add_argument("--task", action="append", default=[], metavar="ID",
                   help="запустить только указанные задания (можно несколько; "
                        "точные task-id из --list-tasks)")
    p.add_argument("--cat", action="append", default=[], metavar="CAT",
                   help="запустить только указанные категории (можно несколько; "
                        "например --cat needle --cat agent)")
    p.add_argument("--limit", type=int, default=0,
                   help="макс. число моделей в прогоне (0 = все)")
    p.add_argument("--resume", action="store_true",
                   help="переиспользовать завершённые модели из results.json")
    p.add_argument("--quiet", action="store_true", help="минимум служебного вывода")
    p.add_argument("--verbose-fails", action="store_true",
                   help="показывать детали провалов в отчёте")
    return p


def main():
    a = build_parser().parse_args()
    LOG.quiet = a.quiet; LOG.verbose_fails = a.verbose_fails
    if a.self_test:
        return self_test(a)
    if a.list_tasks:
        for t in all_tasks():
            if t["cat"] == "go":
                extra = "%d тестов" % t["tests"].count("func Test")
            elif t["cat"] == "html":
                extra = "HTML-документ"
            elif t["cat"] == "plan":
                extra = "план, фикстур: %d" % len(t.get("fixtures") or {})
            elif t["cat"] == "verify":
                extra = "verify, bad-фикстур: %d" % len(t["fixtures"]["bad"])
            elif t["cat"] == "step":
                extra = "шаг плана, go=%s" % t.get("go", False)
            elif t["cat"] == "needle":
                extra = "%d токенов" % t["target_tokens"]
            elif t["cat"] == "ru":
                extra = "русский текст"
            else:
                extra = "инструменты, go=%s" % t.get("go", False)
            flags = "quick" if t.get("quick") else ""
            if t.get("race"):
                flags += " race"
            print("%-22s %-6s %-8s %-24s %s" % (t["id"], t["cat"],
                                               t.get("difficulty", "medium"), extra, flags))
        return 0
    if not a.model_dirs:
        LOG.err("нужен каталог с моделями (или --list-tasks / --self-test)"); return 2
    rmode = (a.reasoning or "").strip().lower()
    if rmode and rmode not in REASONING_MODES:
        LOG.err("--reasoning: ожидается on|off|auto, получено %r" % a.reasoning); return 2
    rbudget = str(a.reasoning_budget or "").strip()
    if rbudget:
        try:
            if int(rbudget) < -1:
                raise ValueError
        except ValueError:
            LOG.err("--reasoning-budget: ожидается -1, 0 или положительное число, "
                    "получено %r" % a.reasoning_budget); return 2
    cfg = Config(a)
    # --- Port-lease (ISSUES #4): до старта серверов, снимается через atexit ---
    cfg.port_auto = (a.port == 0)
    if cfg.port_auto:
        cfg.port = pick_free_port()
        if not cfg.port:
            LOG.err("не удалось выбрать свободный порт (--port 0)"); return 2
    lease, owner = acquire_port_lease(cfg.port)
    if lease is None:
        LOG.err("порт %d арендован процессом %s: %s\n  дождитесь завершения или "
                "укажите --port 0 для авто-выбора свободного порта"
                % (cfg.port, (owner or {}).get("pid"),
                   " ".join((owner or {}).get("argv") or [])[:160]))
        return 2
    atexit.register(release_port_lease, lease)
    if cfg.port_auto:
        LOG.say("Порт: %d (авто-выбор)" % cfg.port)
    for d in cfg.model_dirs:
        if not d.is_dir():
            LOG.err("каталог не найден: %s" % d); return 2
    if not shutil.which(cfg.server_bin):
        LOG.err("не найден %s" % cfg.server_bin); return 2
    # Валидация фильтров (ISSUES #5) — до старта серверов.
    _valid_ids = {t["id"] for t in all_tasks()}
    _unknown = [x for x in cfg.task_ids if x not in _valid_ids]
    if _unknown:
        LOG.err("--task: неизвестные задания: %s (см. --list-tasks)" % ", ".join(_unknown))
        return 2
    _bad_cats = [c for c in cfg.task_cats if c not in CATEGORIES]
    if _bad_cats:
        LOG.err("--cat: неизвестные категории: %s (известны: %s)"
                % (", ".join(_bad_cats), ", ".join(CATEGORIES)))
        return 2

    # --- Конфиг llama-runner: обязателен в режиме --profile, опционален иначе ---
    root, profs = None, {}
    if cfg.profile:
        if not cfg.runner_config or not cfg.runner_config.is_file():
            LOG.err("конфиг llama-runner не найден: %s (укажите --runner-config)"
                    % cfg.runner_config); return 2
        try:
            root, profs = load_runner_profiles(cfg.runner_config)
        except Exception as e:
            LOG.err("конфиг llama-runner не читается: %s" % e); return 2
        if cfg.profile == "root":
            merged = root
        elif cfg.profile in profs:
            merged = profs[cfg.profile]
        else:
            LOG.err("профиль %s не найден в %s (есть: %s)"
                    % (cfg.profile, cfg.runner_config, ", ".join(sorted(profs)) or "–"))
            return 2
        cfg.merged_profile = merged
        cfg.server_args = profile_server_args(merged) + cfg.server_args
        if profs:
            cfg.plan_catalog = catalog_from_profiles(profs)
            cfg.planner_alias = profs.get("auto", {}).get("alias", "auto")
        LOG.say("Профиль %s: %s" % (cfg.profile, " ".join(cfg.server_args)))
    else:
        if not cfg.server_args:
            cfg.server_args = shlex.split(DEFAULT_SERVER_ARGS)
        if cfg.runner_config and cfg.runner_config.is_file():
            try:
                root, profs = load_runner_profiles(cfg.runner_config)
                if profs:
                    cfg.plan_catalog = catalog_from_profiles(profs)
                    cfg.planner_alias = profs.get("auto", {}).get("alias", "auto")
            except Exception as e:
                LOG.warn("конфиг llama-runner не читается (%s) — каталог-фикстура" % e)

    # CLI-флаги размышления перекрывают профиль и дефолт (CLI > профиль > дефолт).
    if cfg.reasoning:
        cfg.server_args = set_flag_value(cfg.server_args, "--reasoning", cfg.reasoning)
    if cfg.reasoning_budget:
        cfg.server_args = set_flag_value(cfg.server_args, "--reasoning-budget",
                                         cfg.reasoning_budget)

    feats = ServerFeatures(cfg.server_bin)
    filtered, dropped = filter_server_args(cfg.server_args, feats.has)
    if dropped:
        LOG.warn("сервер не знает флаги %s — вырезаны из аргументов" % ", ".join(dropped))
    cfg.server_args = filtered

    # Считается ПОСЛЕ фильтрации: вырезанный сервером флаг не должен влиять
    # на бюджеты запросов.
    cfg.reasoning_extra = reasoning_extra_tokens(cfg.server_args)
    eff_mode = (flag_value(cfg.server_args, "--reasoning") or "off").lower()
    eff_budget = flag_value(cfg.server_args, "--reasoning-budget")
    if eff_budget and eff_mode == "off":
        LOG.warn("--reasoning-budget %s задан при --reasoning off — бюджет не используется"
                 % eff_budget)
    if eff_mode != "off" and cfg.reasoning_extra == 0:
        LOG.warn("reasoning=%s без числового бюджета: thinking не ограничен и может "
                 "съесть ответ (задайте --reasoning-budget N)" % eff_mode)
    if cfg.bench_bin:
        bfeats = ServerFeatures(cfg.bench_bin)
        cfg.bench_extra, bdropped = filter_server_args(
            bench_args_from_server_args(cfg.server_args), bfeats.has)
        if bdropped:
            LOG.warn("llama-bench не знает флаги %s — вырезаны" % ", ".join(bdropped))
    else:
        LOG.warn("llama-bench не найден — скорость моделей не измеряется (--bench-bin)")
    if cfg.bench_bin:
        bfeats = ServerFeatures(cfg.bench_bin)
        cfg.bench_feats = bfeats
        cfg.bench_extra, bdropped = filter_server_args(
            bench_args_from_server_args(cfg.server_args), bfeats.has)
        if bdropped:
            LOG.warn("llama-bench не знает флаги %s — вырезаны" % ", ".join(bdropped))
        if "--override-kv" in bdropped:
            cfg.bench_kv_ok = False
            LOG.warn("llama-bench без --override-kv: для моделей с новым пре-токенизатором скорость не измеряется, задания прогоняются как обычно")
    else:
        LOG.warn("llama-bench не найден — скорость моделей не измеряется (--bench-bin)")
    cfg.env_info = collect_env(cfg)
    fp = cfg.fingerprint()
    models = find_models(cfg.model_dirs)
    if not models:
        LOG.err("в каталогах нет .gguf"); return 0
    if cfg.limit:
        models = models[:cfg.limit]
    tasks = select_tasks(cfg)
    if not tasks:
        LOG.err("фильтр не выбрал заданий"); return 2
    LOG.say("Режим: %s" % ("подбор профиля %s" % cfg.profile if cfg.profile
                           else "общий анализ возможностей"))
    LOG.say("Моделей: %d | заданий: %d (%s)" % (len(models), len(tasks), ", ".join(
        "%s=%d" % (c, sum(1 for t in tasks if t["cat"] == c))
        for c in CATEGORIES if any(t["cat"] == c for t in tasks))))
    LOG.say("llama-server: %s %s" % (cfg.server_bin, " ".join(cfg.server_args)))
    if cfg.reasoning_extra:
        LOG.say("Размышление: %s, бюджет %s ток. — бюджеты запросов +%d "
                "(content-бюджеты задач не меняются)"
                % (eff_mode, eff_budget, cfg.reasoning_extra))
    LOG.say("llama-bench: %s%s" % (cfg.bench_bin or "НЕ НАЙДЕН",
                                   (" " + " ".join(cfg.bench_extra)) if cfg.bench_extra else ""))
    LOG.say("Окружение: %s | драйвер %s" % (cfg.env_info.get("gpu") or "CPU/GPU ?",
                                           cfg.env_info.get("driver") or "?"))
    LOG.say("Go: %s | race: %s" % (go_bin() or "НЕ НАЙДЕН — Go-задачи будут пропущены",
                                   "да" if race_available() else "нет"))
    LOG.say("Результаты: %s%s" % (cfg.results_dir, " (resume)" if cfg.resume else ""))
    LOG.say("-" * 60)
    if go_bin() and any(t.get("go") or t["cat"] == "go" for t in tasks):
        okw, dt = warm_go_cache(cfg.gocache, use_race=False)
        LOG.say("Прогрев Go-кэша: %s (%.0fс)" % ("ок" if okw else "не удался", dt))
        if race_available() and any(t.get("race") for t in tasks):
            okw, dt = warm_go_cache(cfg.gocache, use_race=True)
            LOG.say("Прогрев race-тулчейна: %s (%.0fс)" % ("ок" if okw else "не удался", dt))
    prev = load_resume(cfg) if cfg.resume else {}
    rows = []; cur = {"s": None, "row": None}

    def cleanup(sig=None, frm=None):
        try:
            if cur["s"]:
                cur["s"].stop()
        except Exception:
            pass
        if cur["row"] is not None and not cur["row"].get("completed"):
            cur["row"]["interrupted"] = True
        try:
            save_results(rows, cfg)
        except Exception:
            pass
        if sig is not None:
            sys.exit(130)

    signal.signal(signal.SIGINT, cleanup); signal.signal(signal.SIGTERM, cleanup)
    for mp in models:
        name = re.sub(r"\.gguf$", "", mp.name, flags=re.I)
        LOG.say(""); LOG.say("▶ %s" % name)
        key = model_key(mp)
        pr = prev.get(name)
        if (cfg.resume and pr and pr.get("completed")
                and pr.get("fingerprint") == fp and pr.get("model_key") == key):
            LOG.say("  ↩ resume: завершённый результат из предыдущего прогона")
            rows.append(pr); continue
        row = {"name": name, "path": str(mp), "tasks": [], "cats": {}, "skill": None,
               "go_compile": None, "agent": {}, "plan": {}, "speed": {},
               "profiles": {}, "ctx_slot": 0, "label": "",
               "model_key": key, "fingerprint": fp, "completed": False}
        rows.append(row); cur["row"] = row
        if port_busy(cfg.port):
            LOG.err("порт %d занят — пропускаю" % cfg.port)
            row["error"] = "порт занят"; cur["row"] = None; save_results(rows, cfg); continue

        # --- Совместимость модели: --override-kv прямо из метаданных GGUF ---
        model_args, pre = pretokenizer_override_args(mp, taken=cfg.server_args)
        row["pretokenizer"] = pre
        if model_args:
            LOG.say("  🔧 пре-токенизатор '%s' → %s" % (pre, " ".join(model_args)))

        # --- Скорость: llama-bench до старта сервера (модель не делит VRAM) ---
        sp = run_llama_bench(cfg, mp, model_args)
        row["speed"] = sp
        if sp.get("error"):
            LOG.warn("llama-bench: %s" % sp["error"][:140])
        else:
            LOG.say("  ⏱ llama-bench: pp %s t/s · tg %s t/s (%.0fс)" % (
                num(sp.get("pp")), num(sp.get("tg")), sp.get("elapsed") or 0.0))

        # fallback, найденный по stderr bench, достаётся и серверу
        bench_args = sp.get("model_args") or []
        if (_has_kv_key(bench_args, "tokenizer.ggml.pre")
                and not _has_kv_key(model_args, "tokenizer.ggml.pre")):
            model_args = list(bench_args)

        # --- Старт сервера: те же model_args + шаблон + лесенка -ngl при нужде ---
        extra = template_arg(cfg.merged_profile, mp) if cfg.merged_profile else []
        srv, ok, why, model_args = load_server(cfg, mp, name, model_args, extra, state=cur)
        row["model_args"] = model_args
        if not ok:
            LOG.err("не загрузилась: %s" % why); LOG.say(textwrap.indent(srv.tail(8), "     "))
            srv.stop(); cur["s"] = None; cur["row"] = None
            row["error"] = why; save_results(rows, cfg); continue

        ctx, slots = srv.kv()
        cfg.ctx_tokens = ctx
        row["ctx_slot"] = ctx
        LOG.say("  ✅ загружена (%s), ctx/слот %d, слотов %d" % (why, ctx, slots))
        if ctx:
            cfg.token_cap = max(1024, min(TOKEN_CAP, ctx // 2))
        chat = Chat(srv.base, srv.model_id)
        chat.set_tps(sp.get("tg"))
        chat.reasoning_extra = cfg.reasoning_extra
        wr = cfg.workroot / name; wr.mkdir(parents=True, exist_ok=True)
        streak = 0
        for t in tasks:
            if not srv.alive():
                res = infra_result(t, "процесс сервера завершился")
            elif streak >= INFRA_ABORT:
                res = base_result(t, status="skip",
                                  detail="модель прервана: %d infra-сбоев подряд" % streak)
            else:
                try:
                    res = RUNNERS[t["cat"]](chat, t, cfg, wr)
                except Exception as e:
                    res = base_result(t, status="error",
                                      detail="%s: %s" % (type(e).__name__, e))
            if res["status"] in INFRA_STATUSES:
                streak += 1
            elif res["status"] != "skip":
                streak = 0
            row["tasks"].append(res)
            mark = "✅" if res["ok"] else ("⏭" if res["status"] == "skip" else
                                          ("⚠" if res["status"] in INFRA_STATUSES else "❌"))
            extra_s = " [шагов %s, вызовов %s]" % (res.get("steps", "?"), res.get("tool_calls", "?")) \
                if res["cat"] in ("agent", "step") else ""
            if res.get("truncated"):
                extra_s += " [обрезано]"
            LOG.say("  %s %-22s %-6s %3.0f%%%s %s" % (mark, res["id"], res["cat"],
                                                     100 * res["score"], extra_s,
                                                     ("— " + res["detail"][:80])
                                                     if not res["ok"] and res["detail"] else ""))
            for c in CATEGORIES:
                row["cats"][c] = cat_score(row["tasks"], c)
            vals = [v for v in row["cats"].values() if v is not None]
            row["skill"] = sum(vals) / len(vals) if vals else None
            row["go_compile"] = go_compile_rate(row["tasks"])
            row["agent"] = agent_stats(row["tasks"])
            row["plan"] = plan_stats(row["tasks"])
            for pname, spec in PROFILE_SPECS.items():
                row["profiles"][pname] = profile_score(row["tasks"], spec)
        LOG.say("  остановка сервера…"); srv.stop(); cur["s"] = None
        row["completed"] = True; cur["row"] = None
        save_results(rows, cfg)
    LOG.say("-" * 60)
    ordered = sorted(rows, key=lambda r: (r.get("error") is not None, -(r["skill"] or 0)))
    recommendation = None
    if cfg.profile:
        ranked = rank_models(rows, PROFILE_SPECS[cfg.profile])
        ordered = [r for r, _ in ranked] + \
                  [r for r in rows if r not in [x for x, _ in ranked]]
        recommendation = build_recommendation(cfg.profile, ranked,
                                              cfg.merged_profile, cfg.runner_config)
    print_table(ordered, cfg)
    if cfg.profile:
        print_recommendation(recommendation, cfg)
    else:
        print_profile_winners(rows)
    print_details(ordered)
    save_results(rows, cfg, recommendation)
    LOG.say(""); LOG.say("Артефакты: %s/{results.json,results.tsv,results.md,transcripts/}%s"
                         % (cfg.results_dir,
                            " + recommendation.json" if cfg.profile else ""))
    return 1 if any(r.get("error") for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())