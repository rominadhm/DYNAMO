"""Assert historical split identities before starting any fits."""
from dynamo.workflow import key_hash, package, read, require
from pathlib import Path

def verify_folds(catalog, folds):
    config, development, _ = package()
    for actual, expected in zip(folds, config["cv"]["folds"], strict=True):
        require((actual["repeat_id"], actual["fold_id"], actual["seed"], actual["split_seed"])
                == tuple(expected[key] for key in ("repeat", "fold", "seed", "split_seed")),
                "Historical fold seed differs")
        for field, split in (("train_idx", "train"), ("val_idx", "validation")):
            keys = list(catalog.iloc[actual[field]]["group_key"])
            require(len(keys) == len(expected[split]) and key_hash(keys) == expected[f"{split}_sha256"],
                    f"Historical {split} membership differs")
    require(len(development) == 2422, "Unexpected Development size")

def verify_configuration(models, training, weights, batch_size, lags, *, direction_tuned):
    expected = read(Path(__file__).with_name("configurations.json"))
    for model, archive in expected.items():
        settings = models[model].copy()
        if direction_tuned:
            require(settings.pop("direction_dropout") == 0.25, "Unexpected direction dropout")
            require(settings.pop("passive_direction_weight") == 1.0, "Unexpected passive weight")
        if direction_tuned:
            settings["architecture_signature"] = settings["architecture_signature"].removesuffix("_dirdrop25_passw100")
        # The in-memory block specifications are tuples, while JSON stores lists.
        import json
        require(json.loads(json.dumps(settings)) == archive["model_config"], f"{model} model configuration differs")
        require(training == archive["train_config"] and weights == archive["group_loss_weights"]
                and batch_size == archive["trial_batch_size"] and list(lags) == archive["lag_bins"],
                "Historical optimization configuration differs")
