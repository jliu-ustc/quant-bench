"""Operator settings for a managed run. Task definitions remain independent of the harness."""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

import yaml
from pydantic import ValidationError

from .contracts import Task
from quant_bench.data.online import DEFAULT_MARKET_CONCURRENCY


class ConfigError(ValueError):
    pass


def section(value, name, allowed):
    if not isinstance(value, dict):
        raise ConfigError(f"{name} 必须是 YAML 映射")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ConfigError(f"{name} 存在未知字段 {', '.join(sorted(map(str, unknown)))}")
    return value


def setting(values, key, prefix="", required=False):
    field = prefix + key
    value = values.get(key)
    if value is not None and not isinstance(value, str):
        raise ConfigError(f"{field} 必须是字符串")
    value = (value or "").strip()
    if value.startswith("${"):
        match = re.fullmatch(r"\$\{([A-Za-z_][A-Za-z_0-9]*)\}", value)
        if not match:
            raise ConfigError(f"{field} 的环境变量引用无效")
        value = os.getenv(match[1], "").strip()
        if not value:
            raise ConfigError(f"{field} 引用的环境变量 {match[1]} 未设置或为空")
    if required and not value:
        raise ConfigError(f"缺少必填字段 {field}")
    return value


def config_path(directory, value):
    return (directory / Path(value).expanduser()).absolute()


def binary(value, directory, field):
    candidate = str(config_path(directory, value)) if "/" in value else value
    path = shutil.which(candidate)
    if not path:
        raise ConfigError(f"{field} 找不到可执行文件 {candidate}")
    return os.path.abspath(path)


def check_native_model(pi, model):
    # Pi's local registry includes built-in, custom and OAuth-authenticated providers.
    try:
        proc = subprocess.run([pi, "--no-extensions", "--no-skills", "--list-models"],
                              env=dict(os.environ, PI_OFFLINE="1", NO_COLOR="1"),
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ConfigError(f"无法读取 Pi 的可用模型：{type(exc).__name__}") from None
    for line in proc.stdout.splitlines() if proc.returncode == 0 else ():
        parts = line.split()
        if len(parts) >= 2 and model == "/".join(parts[:2]):
            return
    raise ConfigError(f"Pi 找不到已配置凭据的模型 {model}，请检查 model、runtime.pi_agent_dir 或配置 base_url 和 api_key")


def select_profile(cfg, requested, adapters):
    """Keep the operator's experiment identity separate from its launch protocol."""
    profiles = cfg.get("harnesses")
    if not isinstance(profiles, dict) or not all(
            isinstance(k, str) and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", k)
            and not k.lower().endswith((".yaml", ".yml")) for k in profiles):
        raise ConfigError("harnesses 必须是以智能体名称为键的 YAML 映射")
    agent = requested or os.getenv("QUANT_BENCH_AGENT") or setting(cfg, "harness", required=True)
    if agent not in profiles:
        raise ConfigError(f"未知的智能体 {agent}，可用值为 {', '.join(profiles)}")
    prefix = f"harnesses.{agent}"
    profile = profiles[agent]
    if not isinstance(profile, dict):
        raise ConfigError(f"{prefix} 必须是 YAML 映射")
    adapter = profile.get("type", agent if agent in adapters else None)
    if not isinstance(adapter, str) or adapter not in (*adapters, "external"):
        raise ConfigError(f"{prefix}.type 应为 {', '.join(adapters)} 或 external")
    allowed = ["type", "model", "api_key", "base_url"]
    if adapter == "external":
        allowed.extend(["command", "env", "max_tokens"])
    elif adapter != "deepseekharness":
        allowed.extend(["api", "max_tokens", "context_window"])
    return agent, adapter, section(profile, prefix, allowed)


def external_settings(profile, directory, prefix, base):
    argv = profile.get("command")
    if (not isinstance(argv, list) or not argv
            or not all(isinstance(arg, str) and arg.strip() and "\x00" not in arg for arg in argv)):
        raise ConfigError(f"{prefix}command 必须是非空字符串参数列表")
    command = [binary(argv[0], directory, prefix + "command")]
    for arg in argv[1:]:
        # Resolve explicitly relative paths before entering the isolated workspace.
        command.append(str(config_path(directory, arg)) if arg.startswith(("./", "../", "~/")) else arg)
    extra = profile.get("env", {})
    if not isinstance(extra, dict):
        raise ConfigError(f"{prefix}env 必须是 YAML 映射")
    env = {}
    for key in extra:
        if (not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
                or key.startswith(("QUANT_BENCH_", "QB_"))):
            raise ConfigError(f"{prefix}env 的变量名无效或被评测器保留")
        env[key] = setting(extra, key, prefix + "env.", required=True)
    if base:
        env["QUANT_BENCH_BASE_URL"] = base
    if key := setting(profile, "api_key", prefix):
        env["QUANT_BENCH_API_KEY"] = key
    if profile.get("max_tokens") is not None:
        env["QUANT_BENCH_MAX_TOKENS"] = str(profile["max_tokens"])
    return command, env


def configure_research(args, cfg, directory):
    from .data.snapshot.corpus import RESEARCH_SOURCES
    research = cfg.get("research")
    paths = section({} if research is None else research, "research", (*RESEARCH_SOURCES, "financials"))
    if value := setting(paths, "financials", "research."):
        args.financials = config_path(directory, value)
    if not (getattr(args, "research_corpus", None) or os.getenv("QUANT_BENCH_RESEARCH_CORPUS")):
        if "research" in cfg and (set(paths) != {"financials"} or not cfg.get("research_corpus")):
            args.research_corpus = {}
            for kind in paths.keys() - {"financials"}:
                if value := setting(paths, kind, "research."):
                    path = config_path(directory, value)
                    if args.data_mode == "snapshot" and not path.is_file():
                        raise ConfigError(f"research.{kind} 找不到资料库文件 {path}")
                    args.research_corpus[kind] = path
        elif corpus := setting(cfg, "research_corpus"):
            args.research_corpus = config_path(directory, corpus)
    if type(cfg.get("research_online", True)) is not bool:
        raise ConfigError("research_online 必须是布尔值")
    args.research_online = getattr(args, "research_online", False) or cfg.get("research_online", True)
    if not getattr(args, "research_cache", None) and (cache := setting(cfg, "research_cache")):
        args.research_cache = config_path(directory, cache)


def freeze_research(cfg, directory, sources=None, *, digest_cache=None):
    """Resolve versioned research inputs once for all methods in a Harbor experiment."""
    from argparse import Namespace
    from .data.snapshot.corpus import RESEARCH_SOURCES
    kinds = None if sources is None else {k for k, names in RESEARCH_SOURCES.items() if set(names) & sources}
    if kinds is not None and "research" in cfg:
        wanted = kinds | ({"financials"} if "financial_statements" in sources else set())
        cfg = {**cfg, "research": {k: v for k, v in cfg["research"].items() if k in wanted}}
    options = Namespace(data_mode="snapshot")
    configure_research(options, cfg, directory)
    corpus = getattr(options, "research_corpus", os.getenv("QUANT_BENCH_RESEARCH_CORPUS"))
    if isinstance(corpus, dict):
        corpus = {k: str(path) for k, path in corpus.items()}
    elif corpus:
        corpus = str(Path(corpus).resolve())
    financials = getattr(options, "financials", None)
    if kinds is not None and not kinds:
        corpus = {}
    paths = list(corpus.values()) if isinstance(corpus, dict) else ([corpus] if corpus else [])
    if financials:
        paths.append(str(financials))
    files = {}
    saved = json.loads(digest_cache.read_text()) if digest_cache and digest_cache.is_file() else {}
    for name in sorted(set(paths)):
        path = Path(name)
        stamp = research_file_stamp(path)
        previous = saved.get(name, {})
        digest = previous["sha256"] if previous.get("stamp") == stamp else research_digest(path, tuple(stamp))
        if research_file_stamp(path) != stamp:
            raise ConfigError(f"Research database changed during setup: {path}")
        files[name] = {"sha256": digest, "stamp": stamp}
    if digest_cache and any(saved.get(name) != entry for name, entry in files.items()):
        from .harbor import store_json
        store_json(digest_cache, {**saved, **files})
    cache = getattr(options, "research_cache", None)
    return {"mode": "online" if options.research_online else "offline", "corpus": corpus,
            "financials": str(financials) if financials else None, "files": files,
            "cache": str(cache) if options.research_online and cache else None}


def research_file_stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]


from functools import lru_cache


@lru_cache(maxsize=128)
def research_digest(path, stamp):
    from .data.snapshot.schema import sha256_file
    digest = sha256_file(path)
    if tuple(research_file_stamp(path)) != stamp:
        raise ConfigError(f"Research database changed during hashing: {path}")
    return digest


def apply_frozen_research(args, research):
    for name, info in research["files"].items():
        path = Path(name)
        stamp = research_file_stamp(path)
        if stamp != info["stamp"] and research_digest(path, tuple(stamp)) != info["sha256"]:
            raise ConfigError(f"Frozen research database changed: {name}")
    args.research_online = research["mode"] == "online"
    args.research_corpus = research["corpus"]
    args.financials = research["financials"]
    args.research_cache = research["cache"]


def configure_data(args, cfg, directory):
    from .research.gpu import configure as gpu_config
    try:
        args.gpu = gpu_config(cfg.get("gpu"), directory)
    except (TypeError, KeyError, ValueError) as exc:
        raise ConfigError(f"GPU 配置无效 {exc}") from exc
    if getattr(args, "online", False):
        args.data_mode = "online"
    else:
        raw_mode = os.getenv("QUANT_BENCH_DATA_MODE") or setting(cfg, "data_mode") or "snapshot"
        if raw_mode not in {"snapshot", "online"}:
            raise ConfigError(f"data_mode 必须为 snapshot 或 online，当前为 {raw_mode}")
        args.data_mode = raw_mode
    if getattr(args, "snapshot", None) is None:
        args.snapshot = task_snapshot(cfg, directory, args.task_definition)
    research = getattr(args, "frozen_research", None)
    if research is None:
        configure_research(args, cfg, directory)
    else:
        apply_frozen_research(args, research)
    verify_val = cfg.get("verify_snapshot", True)
    if type(verify_val) is not bool:
        raise ConfigError("verify_snapshot 必须是布尔值")
    if not getattr(args, "no_verify_snapshot", False):
        args.verify_snapshot = verify_val
    else:
        args.verify_snapshot = False
    if args.data_mode == "snapshot" and getattr(args, "snapshot", None) is not None:
        snap_root = Path(args.snapshot)
        from .data.snapshot.pools import pool_paths
        indices = args.task_definition.snapshot_indices
        if not ((snap_root / "manifest.json").is_file() or (snap_root / "view_manifest.json").is_file()
                or pool_paths(snap_root, indices)):
            raise ConfigError(f"snapshot_dir 找不到有效的 manifest.json：{snap_root}")


def read_config(path):
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"找不到配置文件 {path}。可将 run.example.yaml 复制为 run.yaml") from None
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f"（第 {mark.line + 1} 行）" if mark else ""
        raise ConfigError(f"{path} 的 YAML 格式无效{where}") from None
    return section(document, "配置", ("matrix", "concurrency", "harness", "backtest", "task", "runs_dir", "library_dir", "factor_batch",
                                     "research_image", "research_image_v2", "data_mode", "snapshots", "snapshot_dir", "research", "research_corpus", "research_cache", "research_online", "verify_snapshot",
                                     "runtime", "harnesses", "gpu"))


def configure(args, harness_names, *, harbor=False, directory=None):
    path = args.config.expanduser().absolute()
    cfg = read_config(path)
    directory = path.parent if directory is None else directory
    mode = cfg.get("backtest", "walk_forward")
    if mode not in ("walk_forward", "fixed"):
        raise ConfigError("backtest 必须为 walk_forward 或 fixed")
    args.fixed = getattr(args, "fixed", False) or mode == "fixed"
    if getattr(args, "command", None) == "mcp":
        args.task_definition = Task.load(args.task)
        configure_data(args, cfg, directory)
        return
    args.agent, args.adapter, profile = select_profile(cfg, args.target, harness_names)
    name = args.adapter
    prefix = f"harnesses.{args.agent}."
    args.max_tokens = profile.get("max_tokens")
    args.pi_max_tokens = args.max_tokens if name in ("pi", "dataelf") else None
    if args.max_tokens is not None and (type(args.max_tokens) is not int or args.max_tokens < 1):
        raise ConfigError(f"{prefix}max_tokens 必须是正整数或 null")
    args.pi_context_window = profile.get("context_window")
    if args.pi_context_window is not None:
        if type(args.pi_context_window) is not int or args.pi_context_window < 1:
            raise ConfigError(f"{prefix}context_window 必须是正整数或 null")
        if args.max_tokens and args.max_tokens > args.pi_context_window:
            raise ConfigError(f"{prefix}max_tokens 不能超过 context_window")
    for field, env_name in (("task", "QUANT_BENCH_TASK"), ("runs_dir", "QUANT_BENCH_RUNS_DIR"),
                            ("library_dir", "QUANT_BENCH_FACTOR_LIBRARY")):
        if getattr(args, field) is None:
            env_path = os.getenv(env_name)
            value = None if env_path else setting(cfg, field, required=field != "library_dir")
            if env_path or value:
                setattr(args, field, Path(env_path).expanduser() if env_path else config_path(directory, value))
    args.task = Path(args.task)
    if not args.task.is_file():
        raise ConfigError(f"task 找不到任务文件 {args.task}")
    try:
        args.task_definition = Task.load(args.task)
    except ValidationError as exc:
        fields = ", ".join(f'{".".join(map(str, issue["loc"])) or "task"} ({issue["msg"]})' for issue in exc.errors(include_input=False))
        raise ConfigError(f"任务 {args.task} 的字段无效：{fields}") from None
    except yaml.YAMLError:
        raise ConfigError(f"任务 {args.task} 的 YAML 格式无效") from None
    except (ValueError, OSError) as exc:
        raise ConfigError(f"任务 {args.task} 无法加载：{exc}") from None
    if args.factor_batch is None:
        args.factor_batch = setting(cfg, "factor_batch") or None
    image = os.getenv("QUANT_BENCH_IMAGE") or setting(cfg, "research_image")
    if image:
        os.environ["QUANT_BENCH_IMAGE"] = image

    if setting(cfg, "research_image_v2"):
        os.environ.setdefault("QUANT_BENCH_IMAGE_V2", setting(cfg, "research_image_v2"))
    configure_data(args, cfg, directory)

    runtime = section(cfg.get("runtime", {}), "runtime", ("harbor_bin", "market_data_concurrency", "dataelf_bin", "pi_bin", "dsh_bin", "node_bin_dir",
                                                          "dataelf_cwd", "pi_agent_dir", "no_proxy_extra"))
    args.market_data_concurrency = runtime.get("market_data_concurrency", DEFAULT_MARKET_CONCURRENCY)
    if type(args.market_data_concurrency) is not int or args.market_data_concurrency < 1:
        raise ConfigError("runtime.market_data_concurrency 必须是正整数")
    bypass = os.getenv("QUANT_BENCH_NO_PROXY_EXTRA") or setting(runtime, "no_proxy_extra")
    if bypass:
        existing = os.getenv("NO_PROXY") or os.getenv("no_proxy")
        os.environ["NO_PROXY"] = os.environ["no_proxy"] = ",".join(filter(None, [existing, bypass]))
    model_env = {"dataelf": "DATAELF_PI_MODEL", "pi": "QUANT_BENCH_PI_MODEL", "deepseekharness": "QUANT_BENCH_DSH_MODEL"}
    args.model = (args.model or os.getenv("QUANT_BENCH_MODEL")
                  or (os.getenv(model_env[name]) if name in model_env else None)
                  or setting(profile, "model", prefix, required=name != "external"))
    if name in ("pi", "dataelf") and ("/" not in args.model or not all(args.model.split("/", 1))):
        raise ConfigError(f"{prefix}model 应为 provider/model")
    base = setting(profile, "base_url", prefix)
    if base:
        try:
            address = urlsplit(base)
            valid = address.scheme in {"http", "https"} and bool(address.hostname)
        except ValueError:
            valid = False
        if not valid:
            raise ConfigError(f"{prefix}base_url 应为 HTTP(S) 服务地址")
    if name == "external":
        args.external_command, args.external_env = external_settings(profile, directory, prefix, base)
        return
    if name == "deepseekharness":
        key = setting(profile, "api_key", prefix) or os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not key:
            raise ConfigError(f"缺少 {prefix}api_key 或环境变量 DEEPSEEK_API_KEY")
        os.environ["DEEPSEEK_API_KEY"] = key
        if base:
            os.environ["DEEPSEEK_BASE_URL"] = base

    for field, env_name in (("node_bin_dir", "QUANT_BENCH_NODE_BIN_DIR"), ("pi_agent_dir", "PI_CODING_AGENT_DIR"),
                            ("dataelf_cwd", "DATAELF_PI_CWD")):
        if ((field == "pi_agent_dir" and name == "deepseekharness") or
                (field == "dataelf_cwd" and name != "dataelf")):
            continue
        value = os.getenv(env_name)
        resolved = Path(value).expanduser().absolute() if value else None
        if not resolved:
            configured = setting(runtime, field, "runtime.")
            resolved = config_path(directory, configured) if configured else None
        if resolved:
            if not resolved.is_dir():
                raise ConfigError(f"runtime.{field} 找不到目录 {resolved}")
            os.environ[env_name] = str(resolved)
            if field == "node_bin_dir":
                os.environ["PATH"] = str(resolved) + os.pathsep + os.environ.get("PATH", "")

    if name == "deepseekharness":
        dsh = os.getenv("QUANT_BENCH_DSH_BIN") or setting(runtime, "dsh_bin") or "dsh"
        os.environ["QUANT_BENCH_DSH_BIN"] = binary(dsh, directory, "runtime.dsh_bin")
        return
    pi = os.getenv("QUANT_BENCH_PI_BIN") or os.getenv("DATAELF_PI_BINARY") or setting(runtime, "pi_bin") or "pi"
    pi = binary(pi, directory, "runtime.pi_bin")
    os.environ["DATAELF_PI_BINARY"] = os.environ["QUANT_BENCH_PI_BIN"] = pi
    if name == "dataelf":
        dataelf = args.dataelf or os.getenv("DATAELF_BIN") or setting(runtime, "dataelf_bin") or "dataelf"
        args.dataelf = binary(dataelf, directory, "runtime.dataelf_bin")
    key = setting(profile, "api_key", prefix)
    api = setting(profile, "api", prefix)
    if base or key or api:
        if not (key and base):
            raise ConfigError(f"{prefix}base_url 和 {prefix}api_key 需要一起配置")
        provider, model_id = args.model.split("/", 1)
        # Pass the credential only to the temporary Pi profile, never on argv.
        os.environ["QUANT_BENCH_PI_API_KEY"] = key
        args.pi_gateway = (provider, model_id, base, api or "openai-completions")
    else:
        check_native_model(pi, args.model)


def prepare_pi_profile(gateway, root, env, *, model_name=None, max_tokens=None, context_window=None):
    """Override only the selected model in the temporary per-run Pi registry."""
    if gateway:
        provider, model_id, base, api = gateway
    elif max_tokens is not None or context_window is not None:
        provider, model_id = model_name.split("/", 1)
    else:
        return
    original = Path(env.get("PI_CODING_AGENT_DIR") or Path.home() / ".pi/agent")
    profile = root / "pi" / "agent"
    profile.mkdir(mode=0o700, parents=True)
    npm = original.parent / "npm"
    if npm.is_dir():
        (profile.parent / "npm").symlink_to(npm.resolve(), target_is_directory=True)
    registry = original / "models.json"
    providers = json.loads(registry.read_text()).get("providers", {}) if registry.is_file() else {}
    connection = providers.get(provider, {})
    model = next((m for m in connection.get("models", []) if m["id"] == model_id), None)
    if gateway:
        # DataElf forwards this standard credential variable to its Pi subprocess.
        env["OPENAI_API_KEY"] = env.pop("QUANT_BENCH_PI_API_KEY")
        model = model or {"id": model_id, "name": model_id}
        connection = {"baseUrl": base, "api": api, "apiKey": "${OPENAI_API_KEY}", "models": [model]}
    else:
        # Native Pi still uses its existing authentication and settings.
        for filename in ("auth.json", "settings.json"):
            source = original / filename
            if source.is_file():
                (profile / filename).symlink_to(source.resolve())
        if model is None:
            # Built-in models do not have an entry in the custom models list.
            model = connection.setdefault("modelOverrides", {}).setdefault(model_id, {})
    if max_tokens is not None:
        model["maxTokens"] = max_tokens
    if context_window is not None:
        model["contextWindow"] = context_window
    target = profile / "models.json"
    target.touch(mode=0o600)
    target.write_text(json.dumps({"providers": {provider: connection}}))
    env["PI_CODING_AGENT_DIR"] = str(profile)


def snapshot_setting(config, market):
    mapping = section(config.get("snapshots", {}), "snapshots", ("cn", "us"))
    env = os.getenv("QB_SNAPSHOT_" + market.upper()) or os.getenv("QUANT_BENCH_SNAPSHOT_DIR")
    return env, setting(mapping, market) or (setting(config, "snapshot_dir") if market == "cn" else None)


def task_snapshot(config, directory, task):
    env, configured = snapshot_setting(config, task.market)
    if not (env or configured):
        return None
    root = Path(env).expanduser().absolute() if env else config_path(directory, configured)
    if task.dynamic_universe and "+" not in task.universe:
        pool = root / task.universe
        if (pool / "manifest.json").is_file():
            return pool
    return root


# === Packaged resource root lookup (from resources.py) ===
"""Locate versioned resources in a source checkout or an installed distribution."""
from pathlib import Path
import sysconfig


def resource_root():
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "tasks/factor").is_dir() and (checkout / "pyproject.toml").is_file():
        return checkout
    installed = Path(sysconfig.get_path("data")) / "share/quant-bench"
    if not (installed / "tasks").is_dir():
        raise FileNotFoundError(f"QuantBench task resources missing: {installed}")
    return installed
