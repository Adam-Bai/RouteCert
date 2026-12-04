from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "implementation" / "34_train_shared_rr_v4_pooled_event_matched.py"

TARGET = ROOT / "implementation" / "43_train_shared_rr_v4_1_fixed30_valonly.py"


def replace_once(
    text: str,
    old: str,
    new: str,
    label: str,
) -> str:
    count = text.count(old)

    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one match, found {count}"
        )

    return text.replace(old, new, 1)


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Missing source script: {SOURCE}")

    if TARGET.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing target: {TARGET}"
        )

    text = SOURCE.read_text(encoding="utf-8")

    # Independent result/checkpoint namespace and experiment identity.
    text = text.replace(
        "shared_rr_v4_pooled_event_matched",
        "shared_rr_v4_1_fixed30_valonly",
    )

    text = replace_once(
        text,
        '''    parser.add_argument(
        "--eval-every",
        type=int,
        default=1,
    )
''',
        '''    parser.add_argument(
        "--eval-every",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help=(
            "Explicitly evaluate the held-out test split after "
            "validation selection. Disabled by default."
        ),
    )
''',
        "add --evaluate-test",
    )

    text = replace_once(
        text,
        '''    print("Checkpoint select: global macro validation AUPRC")
    print("Test use:          final once, after validation selection")
    print("Determinism:       enabled")
''',
        '''    print("Checkpoint select: global macro validation AUPRC")
    print("Training horizon:  fixed; no early stopping")
    print("Epoch artifacts:   checkpoint + patient-level val metrics")
    print(
        "Test use:          "
        + (
            "enabled explicitly after validation selection"
            if args.evaluate_test
            else "disabled; test split is untouched"
        )
    )
    print("Determinism:       enabled")
''',
        "replace run description",
    )

    text = replace_once(
        text,
        '''        for _, item in table.iterrows():
            record = load_recording(
''',
        '''        for _, item in table.iterrows():
            if (
                str(item["split"]) == "test"
                and not args.evaluate_test
            ):
                continue

            record = load_recording(
''',
        "skip test loading by default",
    )

    text = replace_once(
        text,
        '''        if not train_records or not val_records or not test_records:
            raise RuntimeError(
                f"Incomplete splits for {patient}"
            )
''',
        '''        splits_complete = bool(train_records) and bool(val_records)

        if args.evaluate_test:
            splits_complete = splits_complete and bool(test_records)

        if not splits_complete:
            raise RuntimeError(
                f"Incomplete required splits for {patient}; "
                f"evaluate_test={args.evaluate_test}"
            )
''',
        "conditional split requirement",
    )

    text = replace_once(
        text,
        '''    run_dir = RESULT_ROOT / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    best_epoch = -1
''',
        '''    run_dir = RESULT_ROOT / f"seed_{args.seed}"

    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            "Refusing to overwrite a non-empty run directory: "
            f"{run_dir}"
        )

    run_dir.mkdir(parents=True, exist_ok=False)

    checkpoint_dir = CHECKPOINT_ROOT / f"seed_{args.seed}"

    if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise FileExistsError(
            "Refusing to overwrite a non-empty checkpoint directory: "
            f"{checkpoint_dir}"
        )

    checkpoint_dir.mkdir(parents=True, exist_ok=False)

    epoch_checkpoint_dir = checkpoint_dir / "epochs"
    epoch_checkpoint_dir.mkdir(parents=True, exist_ok=False)

    best_epoch = -1
''',
        "immutable run/checkpoint directory",
    )

    text = replace_once(
        text,
        '''            macro_score = select_macro_validation_score(
                val_patient_metrics
            )

            row["val_macro_branch_auprc"] = macro_score
            row["val_macro_reset_auprc"] = float(
                val_patient_metrics["reset_auprc"].mean()
            )
            row["val_macro_retrieve_auprc"] = float(
                val_patient_metrics["retrieve_auprc"].mean()
            )
''',
        '''            macro_score = select_macro_validation_score(
                val_patient_metrics
            )

            patient_branch_average = 0.5 * (
                val_patient_metrics["reset_auprc"]
                + val_patient_metrics["retrieve_auprc"]
            )

            row["val_macro_branch_auprc"] = macro_score
            row["val_median_branch_auprc"] = float(
                patient_branch_average.median()
            )
            row["val_min_branch_auprc"] = float(
                patient_branch_average.min()
            )
            row["val_max_branch_auprc"] = float(
                patient_branch_average.max()
            )
            row["val_macro_reset_auprc"] = float(
                val_patient_metrics["reset_auprc"].mean()
            )
            row["val_macro_retrieve_auprc"] = float(
                val_patient_metrics["retrieve_auprc"].mean()
            )

            val_patient_metrics.assign(
                epoch=epoch,
                patient_branch_auprc=patient_branch_average,
            ).to_csv(
                run_dir / f"val_patient_metrics_epoch_{epoch:03d}.csv",
                index=False,
            )
''',
        "add per-epoch patient validation metrics",
    )

    text = replace_once(
        text,
        '''            if macro_score > best_score:
                best_epoch = epoch
                best_score = macro_score
                best_state = copy.deepcopy(
                    model.state_dict()
                )
                best_val_patient_metrics = (
                    val_patient_metrics.copy()
                )

        history_rows.append(row)
''',
        '''            is_best = macro_score > best_score

            if is_best:
                best_epoch = epoch
                best_score = macro_score
                best_state = copy.deepcopy(
                    model.state_dict()
                )
                best_val_patient_metrics = (
                    val_patient_metrics.copy()
                )

            row["is_best_macro_checkpoint"] = bool(is_best)

            torch.save(
                {
                    "experiment": "shared_rr_v4_1_fixed30_valonly",
                    "seed": args.seed,
                    "epoch": epoch,
                    "is_best_macro_checkpoint": bool(is_best),
                    "validation_macro_score": float(macro_score),
                    "validation_median_score": float(
                        row["val_median_branch_auprc"]
                    ),
                    "validation_min_score": float(
                        row["val_min_branch_auprc"]
                    ),
                    "validation_max_score": float(
                        row["val_max_branch_auprc"]
                    ),
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "lr": args.lr,
                    "pos_weight": args.pos_weight,
                    "model_state_dict": copy.deepcopy(
                        model.state_dict()
                    ),
                },
                epoch_checkpoint_dir / f"epoch_{epoch:03d}.pt",
            )

        history_rows.append(row)
''',
        "save every epoch",
    )

    text = replace_once(
        text,
        '''    checkpoint_dir = CHECKPOINT_ROOT / f"seed_{args.seed}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / "best_global_val.pt"
''',
        '''    checkpoint_path = checkpoint_dir / "best_global_val.pt"
''',
        "remove duplicate checkpoint directory creation",
    )

    old_test_block = '''    test_prediction, test_patient_metrics = evaluate_records(
        model=model,
        records_by_patient=test_records_by_patient,
        normalizers=normalizers,
        device=device,
    )

    val_prediction.to_csv(
        run_dir / "val_predictions.csv",
        index=False,
    )

    test_prediction.to_csv(
        run_dir / "test_predictions.csv",
        index=False,
    )

    val_patient_metrics.to_csv(
        run_dir / "val_patient_metrics.csv",
        index=False,
    )

    test_patient_metrics.to_csv(
        run_dir / "test_patient_metrics.csv",
        index=False,
    )
'''

    new_test_block = '''    test_prediction = None
    test_patient_metrics = None

    val_prediction.to_csv(
        run_dir / "val_predictions.csv",
        index=False,
    )

    val_patient_metrics.to_csv(
        run_dir / "val_patient_metrics.csv",
        index=False,
    )

    if args.evaluate_test:
        test_prediction, test_patient_metrics = evaluate_records(
            model=model,
            records_by_patient=test_records_by_patient,
            normalizers=normalizers,
            device=device,
        )

        test_prediction.to_csv(
            run_dir / "test_predictions.csv",
            index=False,
        )

        test_patient_metrics.to_csv(
            run_dir / "test_patient_metrics.csv",
            index=False,
        )
'''

    text = replace_once(
        text,
        old_test_block,
        new_test_block,
        "make final test optional",
    )

    old_summary_block = '''    global_val = summarize_prediction(val_prediction)
    global_test = summarize_prediction(test_prediction)

    global_summary = pd.DataFrame(
        [
            {
                "split": "val",
                "best_epoch": best_epoch,
                "best_macro_validation_score": best_score,
                **global_val,
            },
            {
                "split": "test",
                "best_epoch": best_epoch,
                "best_macro_validation_score": best_score,
                **global_test,
            },
        ]
    )
'''

    new_summary_block = '''    global_val = summarize_prediction(val_prediction)

    global_summary_rows = [
        {
            "split": "val",
            "best_epoch": best_epoch,
            "best_macro_validation_score": best_score,
            **global_val,
        }
    ]

    global_test = None

    if test_prediction is not None:
        global_test = summarize_prediction(test_prediction)

        global_summary_rows.append(
            {
                "split": "test",
                "best_epoch": best_epoch,
                "best_macro_validation_score": best_score,
                **global_test,
            }
        )

    global_summary = pd.DataFrame(global_summary_rows)
'''

    text = replace_once(
        text,
        old_summary_block,
        new_summary_block,
        "conditional global test summary",
    )

    old_print_block = '''    print("\\n===== TEST PER-PATIENT METRICS =====")
    print(
        test_patient_metrics[
            [
                "patient",
                "n_positive",
                "reset_auprc",
                "retrieve_auprc",
                "reset_oracle_fraction",
                "reset_oracle_fraction_positive",
                "mean_reset_regret_rr",
                "mean_retrieve_regret_rr",
            ]
        ].to_string(index=False)
    )

    print("\\n===== TEST GLOBAL METRICS =====")
    print(
        pd.DataFrame([global_test])[
            [
                "n_windows",
                "n_positive",
                "reset_auroc",
                "retrieve_auroc",
                "reset_auprc",
                "retrieve_auprc",
                "reset_oracle_fraction",
                "reset_oracle_fraction_positive",
                "mean_reset_regret_rr",
                "mean_retrieve_regret_rr",
            ]
        ].to_string(index=False)
    )

    print(f"\\n[OK] Results: {run_dir}")
    print(f"[OK] Checkpoint: {checkpoint_path}")
'''

    new_print_block = '''    if test_patient_metrics is not None and global_test is not None:
        print("\\n===== TEST PER-PATIENT METRICS =====")
        print(
            test_patient_metrics[
                [
                    "patient",
                    "n_positive",
                    "reset_auprc",
                    "retrieve_auprc",
                    "reset_oracle_fraction",
                    "reset_oracle_fraction_positive",
                    "mean_reset_regret_rr",
                    "mean_retrieve_regret_rr",
                ]
            ].to_string(index=False)
        )

        print("\\n===== TEST GLOBAL METRICS =====")
        print(
            pd.DataFrame([global_test])[
                [
                    "n_windows",
                    "n_positive",
                    "reset_auroc",
                    "retrieve_auroc",
                    "reset_auprc",
                    "retrieve_auprc",
                    "reset_oracle_fraction",
                    "reset_oracle_fraction_positive",
                    "mean_reset_regret_rr",
                    "mean_retrieve_regret_rr",
                ]
            ].to_string(index=False)
        )
    else:
        print(
            "\\n===== TEST =====\\n"
            "Disabled. No test cache was loaded or evaluated."
        )

    print(f"\\n[OK] Results: {run_dir}")
    print(f"[OK] Best checkpoint: {checkpoint_path}")
    print(f"[OK] Epoch checkpoints: {epoch_checkpoint_dir}")
'''

    text = replace_once(
        text,
        old_print_block,
        new_print_block,
        "conditional final reporting",
    )

    text = text.replace(
        'parser.add_argument("--epochs", type=int, default=30)',
        'parser.add_argument("--epochs", type=int, default=30)',
    )

    TARGET.write_text(text, encoding="utf-8")

    print(f"[OK] Created: {TARGET}")
    print(f"[OK] Source:  {SOURCE}")


if __name__ == "__main__":
    main()
