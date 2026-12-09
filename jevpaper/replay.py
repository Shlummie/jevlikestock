"""Offline deterministic replay: deliberately no HTTP client or API credential loading."""
import argparse
import json
import zipfile
from .config import Config, digest, code_hash
from .core import Core
from .config_v1 import Config as ConfigV1
from .core_v1 import Core as CoreV1
from .config_v2 import Config as ConfigV2
from .core_v2 import Core as CoreV2
from .config_v3 import Config as ConfigV3
from .core_v3 import Core as CoreV3
from .experiment import ExperimentConfig
from .experiment_core import ExperimentCore
from .rules import RulesConfig
from .rules_core import RulesCore
from .jev_rules import JevRulesConfig
from .jev_rules_core import JevRulesCore
from .candle_rules import CandleRulesConfig
from .candle_rules_core import CandleRulesCore
from .diagnostic import DiagnosticConfig
from .diagnostic_core import DiagnosticCore
from .journal import Journal


def replay(metadata, inputs):
    version = metadata.get("reducer_version", 1)
    if version not in (1, 2, 3, 4, 5, 6, 7, 8, 9):
        raise ValueError("Unsupported recorded experiment version")
    config_type, core_type = {1: (ConfigV1, CoreV1), 2: (ConfigV2, CoreV2),
                              3: (ConfigV3, CoreV3), 4: (Config, Core), 5: (ExperimentConfig, ExperimentCore),
                              6: (RulesConfig, RulesCore), 7: (JevRulesConfig, JevRulesCore),
                              8: (CandleRulesConfig, CandleRulesCore),
                              9: (DiagnosticConfig, DiagnosticCore)}[version]
    args = {"carry": metadata.get("carry")} if version >= 5 else {}
    if version == 9:
        args["baseline"] = metadata.get("baseline")
    core = core_type(config_type(**metadata["config"]), metadata["id"], metadata["mode"], metadata["source"], metadata.get("balances"), **args)
    core.config_identity = metadata.get("config_hash", core.config_identity)
    core.prompt_identity = metadata.get("prompt_hash", core.prompt_identity)
    generated = []
    for event in inputs:
        generated.extend(core.apply(event))
    return core, generated


def verify_session(journal, session_id):
    # Capture one committed prefix while the worker can still be receiving events.
    with journal.lock:
        meta = next(m for m in journal.sessions() if m["id"] == session_id)
        inputs = journal.rows(session_id, True)
        expected = journal.rows(session_id, False)
    core, actual = replay(meta, inputs)
    return core, {"session_id": session_id, "matches": digest(actual) == digest(expected),
                  "recorded_sha256": digest(expected), "replayed_sha256": digest(actual),
                  "input_events": len(inputs), "ledger_events": len(actual),
                  "decisions": len(core.decisions), "fills": len(core.fills), "api_calls_made": 0,
                  "code_hash_matches": meta.get("code_hash") == code_hash()}


def main():
    parser = argparse.ArgumentParser(description="Replay journaled inputs and original Jev answers, offline")
    parser.add_argument("--database", default="data/jevpaper.sqlite3")
    parser.add_argument("--session")
    parser.add_argument("--archive")
    args = parser.parse_args()
    if args.archive:
        with zipfile.ZipFile(args.archive) as z:
            meta = json.loads(z.read("experiment.json"))
            inputs = [json.loads(x) for x in z.read("recorded_inputs.jsonl").decode().splitlines()]
            expected = [json.loads(x) for x in z.read("derived_ledger.jsonl").decode().splitlines()]
        core, actual = replay(meta, inputs)
        result = {"matches": digest(actual) == digest(expected), "decisions": len(core.decisions), "api_calls_made": 0}
    else:
        j = Journal(args.database)
        sid = args.session or j.sessions()[-1]["id"]
        _, result = verify_session(j, sid)
        j.close()
    print(json.dumps(result, indent=2))
    if not result["matches"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
