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
from .data.akshare_skill import DEFAULT_MARKET_CONCURRENCY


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


def configure_data(args, cfg, directory):
    if getattr(args, "online", False):
        args.data_mode = "online"
    else:
        raw_mode = os.getenv("QUANT_BENCH_DATA_MODE") or setting(cfg, "data_mode") or "snapshot"
        if raw_mode not in {"snapshot", "online"}:
            raise ConfigError(f"data_mode 必须为 snapshot 或 online，当前为 {raw_mode}")
        args.data_mode = raw_mode
    if getattr(args, "snapshot", None) is None:
        env_snap = os.getenv("QUANT_BENCH_SNAPSHOT_DIR")
        cfg_snap = None if env_snap else setting(cfg, "snapshot_dir")
        if env_snap:
            args.snapshot = Path(env_snap).expanduser().absolute()
        elif cfg_snap:
            args.snapshot = config_path(directory, cfg_snap)
    if not (getattr(args, "research_corpus", None) or os.getenv("QUANT_BENCH_RESEARCH_CORPUS")):
        if "research" in cfg:
            from .data.snapshot.corpus import RESEARCH_SOURCES

            paths = section(cfg["research"] if cfg["research"] is not None else {}, "research", RESEARCH_SOURCES)
            args.research_corpus = {}
            for kind in paths:
                if value := setting(paths, kind, "research."):
                    path = config_path(directory, value)
                    if args.data_mode == "snapshot" and not path.is_file():
                        raise ConfigError(f"research.{kind} 找不到资料库文件 {path}")
                    args.research_corpus[kind] = path
        elif corpus := setting(cfg, "research_corpus"):
            args.research_corpus = config_path(directory, corpus)
    verify_val = cfg.get("verify_snapshot", True)
    if type(verify_val) is not bool:
        raise ConfigError("verify_snapshot 必须是布尔值")
    if not getattr(args, "no_verify_snapshot", False):
        args.verify_snapshot = verify_val
    else:
        args.verify_snapshot = False
    if args.data_mode == "snapshot" and getattr(args, "snapshot", None) is not None:
        snap_root = Path(args.snapshot)
        if not (snap_root / "manifest.json").is_file() and not (snap_root / "view_manifest.json").is_file():
            raise ConfigError(f"snapshot_dir 找不到有效的 manifest.json：{snap_root}")


def configure(args, harness_names=None):
    path = args.config.expanduser().absolute()
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"找不到配置文件 {path}。可将 run.example.yaml 复制为 run.yaml") from None
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f"（第 {mark.line + 1} 行）" if mark else ""
        raise ConfigError(f"{path} 的 YAML 格式无效{where}") from None
    cfg = section(document, "配置", ("harness", "task", "runs_dir", "library_dir", "factor_batch",
                                     "research_image", "data_mode", "snapshot_dir", "research", "research_corpus", "verify_snapshot",
                                     "runtime", "harnesses"))
    directory = path.parent
    if harness_names is None:  # Standalone MCP only needs the data settings.
        return configure_data(args, cfg, directory)
    args.agent = (args.target if args.target in harness_names else None) or os.getenv("QUANT_BENCH_AGENT") or setting(cfg, "harness", required=True)
    if args.agent not in harness_names:
        raise ConfigError(f"未知的 harness {args.agent}，可用值为 {', '.join(harness_names)}")
    profiles = section(cfg.get("harnesses"), "harnesses", harness_names)
    name = args.agent
    prefix = f"harnesses.{name}."
    profile = section(profiles.get(name), prefix.rstrip("."), ("model", "api_key", "base_url") if name == "deepseekharness"
                      else ("model", "api_key", "base_url", "api"))
    for field, env_name in (("task", "QUANT_BENCH_TASK"), ("runs_dir", "QUANT_BENCH_RUNS_DIR"),
                            ("library_dir", "QUANT_BENCH_FACTOR_LIBRARY")):
        if getattr(args, field) is None:
            env_path = os.getenv(env_name)
            value = None if env_path else setting(cfg, field, required=field != "library_dir")
            if env_path or value:
                setattr(args, field, Path(env_path).expanduser() if env_path else config_path(directory, value))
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

    configure_data(args, cfg, directory)

    runtime = section(cfg.get("runtime", {}), "runtime", ("market_data_concurrency", "dataelf_bin", "pi_bin", "dsh_bin", "node_bin_dir",
                                                          "dataelf_cwd", "pi_agent_dir", "no_proxy_extra"))
    args.market_data_concurrency = runtime.get("market_data_concurrency", DEFAULT_MARKET_CONCURRENCY)
    if type(args.market_data_concurrency) is not int or args.market_data_concurrency < 1:
        raise ConfigError("runtime.market_data_concurrency 必须是正整数")
    bypass = os.getenv("QUANT_BENCH_NO_PROXY_EXTRA") or setting(runtime, "no_proxy_extra")
    if bypass:
        existing = os.getenv("NO_PROXY") or os.getenv("no_proxy")
        os.environ["NO_PROXY"] = os.environ["no_proxy"] = ",".join(filter(None, [existing, bypass]))
    model_env = {"dataelf": "DATAELF_PI_MODEL", "pi": "QUANT_BENCH_PI_MODEL", "deepseekharness": "QUANT_BENCH_DSH_MODEL"}
    args.model = args.model or os.getenv("QUANT_BENCH_MODEL") or os.getenv(model_env[name]) or setting(profile, "model", prefix, required=True)
    if name != "deepseekharness" and "/" not in args.model:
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
        if not provider or not model_id:
            raise ConfigError(f"{prefix}model 应为 provider/model")
        # Pass the credential only to the temporary Pi profile, never on argv.
        os.environ["QUANT_BENCH_PI_API_KEY"] = key
        args.pi_gateway = (provider, model_id, base, api or "openai-completions")
    else:
        check_native_model(pi, args.model)


def prepare_pi_profile(gateway, root, env):
    """Materialize a private native configuration for this process tree only."""
    provider, model_id, base, api = gateway
    original = Path(env.get("PI_CODING_AGENT_DIR") or Path.home() / ".pi/agent")
    profile = root / "pi" / "agent"
    profile.mkdir(mode=0o700, parents=True)
    npm = original.parent / "npm"
    if npm.is_dir():
        (profile.parent / "npm").symlink_to(npm.resolve(), target_is_directory=True)
    # Preserve model-specific protocol options when reusing an installed Pi model.
    model = {"id": model_id, "name": model_id}
    registry = original / "models.json"
    if registry.is_file():
        providers = json.loads(registry.read_text()).get("providers", {})
        model = next((m for m in providers.get(provider, {}).get("models", []) if m["id"] == model_id), model)
    # DataElf forwards this standard credential variable to its Pi subprocess.
    env["OPENAI_API_KEY"] = env.pop("QUANT_BENCH_PI_API_KEY")
    connection = {"baseUrl": base, "api": api, "apiKey": "${OPENAI_API_KEY}", "models": [model]}
    target = profile / "models.json"
    target.touch(mode=0o600)
    target.write_text(json.dumps({"providers": {provider: connection}}))
    env["PI_CODING_AGENT_DIR"] = str(profile)
