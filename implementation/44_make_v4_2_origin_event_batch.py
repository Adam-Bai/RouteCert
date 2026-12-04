from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT
    / "implementation"
    / "43_train_shared_rr_v4_1_fixed30_valonly.py"
)

TARGET = (
    ROOT
    / "implementation"
    / "44_train_shared_rr_v4_2_origin_event_batch.py"
)


def replace_once(
    text: str,
    old: str,
    new: str,
    label: str,
) -> str:
    count = text.count(old)

    if count != 1:
        raise RuntimeError(
            f"{label}: expected one match, found {count}"
        )

    return text.replace(old, new, 1)


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Missing source: {SOURCE}")

    if TARGET.exists():
        raise FileExistsError(
            f"Refusing to overwrite target: {TARGET}"
        )

    text = SOURCE.read_text(encoding="utf-8")

    text = text.replace(
        "shared_rr_v4_1_fixed30_valonly",
        "shared_rr_v4_2_origin_event_batch",
    )

    old_dataclass = '''@dataclass
class TrainingChunk:
    chunk_id: str
    patient: str
    recording: str
    role: str
    negative_source: str
    event_band: str
    x: np.ndarray
    a: np.ndarray
    target_mask: np.ndarray
    target_label: np.ndarray
'''

    new_dataclass = '''@dataclass
class TrainingChunk:
    chunk_id: str
    patient: str
    recording: str
    role: str
    negative_source: str
    event_band: str
    origin_event_key: tuple[str, str, int]
    x: np.ndarray
    a: np.ndarray
    target_mask: np.ndarray
    target_label: np.ndarray
'''

    text = replace_once(
        text,
        old_dataclass,
        new_dataclass,
        "TrainingChunk dataclass",
    )

    old_training_chunk = '''                role=role,
                negative_source=str(row["negative_source"]),
                event_band=str(row["event_band"]),
                x=normalize_x(record.x[positions], mean, std),
'''

    new_training_chunk = '''                role=role,
                negative_source=str(row["negative_source"]),
                event_band=str(row["event_band"]),
                origin_event_key=(
                    str(row["origin_event_patient"]),
                    str(row["origin_event_recording"]),
                    int(row["origin_event_seizure_index"]),
                ),
                x=normalize_x(record.x[positions], mean, std),
'''

    text = replace_once(
        text,
        old_training_chunk,
        new_training_chunk,
        "origin-event key in TrainingChunk",
    )

    old_train_function_start = '''def train_one_epoch(
    model: SharedRetrieveResetModel,
    chunks: list[TrainingChunk],
    optimizer: torch.optim.Optimizer,
    pos_weight: float,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    model.train()

    positive_weight = torch.tensor(
        [pos_weight],
        dtype=torch.float32,
        device=device,
    )

    order = rng.permutation(len(chunks))

    total_losses = []
    reset_losses = []
    retrieve_losses = []

    for item in order:
        chunk = chunks[int(item)]

        optimizer.zero_grad(set_to_none=True)

        reset_logits, retrieve_logits, y = forward_chunk(
            model=model,
            chunk=chunk,
            device=device,
        )

        reset_loss = F.binary_cross_entropy_with_logits(
            reset_logits,
            y,
            pos_weight=positive_weight,
        )

        retrieve_loss = F.binary_cross_entropy_with_logits(
            retrieve_logits,
            y,
            pos_weight=positive_weight,
        )

        total_loss = 0.5 * (
            reset_loss + retrieve_loss
        )

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        optimizer.step()

        total_losses.append(float(total_loss.detach().cpu()))
        reset_losses.append(float(reset_loss.detach().cpu()))
        retrieve_losses.append(
            float(retrieve_loss.detach().cpu())
        )

    return {
        "train_loss": float(np.mean(total_losses)),
        "train_reset_loss": float(np.mean(reset_losses)),
        "train_retrieve_loss": float(
            np.mean(retrieve_losses)
        ),
    }
'''

    new_train_function = '''def group_chunks_by_origin_event(
    chunks: list[TrainingChunk],
) -> list[tuple[tuple[str, str, int], list[TrainingChunk]]]:
    groups: dict[
        tuple[str, str, int],
        list[TrainingChunk],
    ] = {}

    for chunk in chunks:
        groups.setdefault(
            chunk.origin_event_key,
            [],
        ).append(chunk)

    output = []

    for key in sorted(groups):
        group = groups[key]

        positive = [
            chunk for chunk in group
            if chunk.role == "positive"
        ]

        negative = [
            chunk for chunk in group
            if chunk.role == "negative"
        ]

        if len(positive) != 1 or len(negative) != 3:
            raise RuntimeError(
                "Each origin event must contain exactly one positive "
                f"and three negatives. key={key}, "
                f"positive={len(positive)}, negative={len(negative)}"
            )

        if any(
            len(chunk.target_label) != 15
            for chunk in group
        ):
            raise RuntimeError(
                f"Unexpected target length in origin event {key}"
            )

        output.append((key, group))

    return output


def train_one_epoch(
    model: SharedRetrieveResetModel,
    chunks: list[TrainingChunk],
    optimizer: torch.optim.Optimizer,
    pos_weight: float,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    """
    One optimizer update per origin seizure event.

    Each update jointly contains:
        one 0--30 s positive pre-onset target chunk
        three matched negative target chunks

    The BCE objective is unchanged relative to averaging the four
    equal-length chunk losses; only gradient-update granularity changes.
    """
    model.train()

    positive_weight = torch.tensor(
        [pos_weight],
        dtype=torch.float32,
        device=device,
    )

    event_batches = group_chunks_by_origin_event(chunks)

    order = rng.permutation(len(event_batches))

    total_losses = []
    reset_losses = []
    retrieve_losses = []

    for item in order:
        _event_key, event_chunks = event_batches[int(item)]

        optimizer.zero_grad(set_to_none=True)

        reset_parts = []
        retrieve_parts = []
        label_parts = []

        for chunk in event_chunks:
            reset_logits, retrieve_logits, y = forward_chunk(
                model=model,
                chunk=chunk,
                device=device,
            )

            reset_parts.append(reset_logits)
            retrieve_parts.append(retrieve_logits)
            label_parts.append(y)

        reset_logits_all = torch.cat(reset_parts, dim=0)
        retrieve_logits_all = torch.cat(retrieve_parts, dim=0)
        y_all = torch.cat(label_parts, dim=0)

        reset_loss = F.binary_cross_entropy_with_logits(
            reset_logits_all,
            y_all,
            pos_weight=positive_weight,
        )

        retrieve_loss = F.binary_cross_entropy_with_logits(
            retrieve_logits_all,
            y_all,
            pos_weight=positive_weight,
        )

        total_loss = 0.5 * (
            reset_loss + retrieve_loss
        )

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=5.0,
        )

        optimizer.step()

        total_losses.append(float(total_loss.detach().cpu()))
        reset_losses.append(float(reset_loss.detach().cpu()))
        retrieve_losses.append(
            float(retrieve_loss.detach().cpu())
        )

    return {
        "train_loss": float(np.mean(total_losses)),
        "train_reset_loss": float(np.mean(reset_losses)),
        "train_retrieve_loss": float(
            np.mean(retrieve_losses)
        ),
        "n_optimizer_updates": float(len(event_batches)),
        "n_chunk_forwards": float(len(chunks)),
    }
'''

    text = replace_once(
        text,
        old_train_function_start,
        new_train_function,
        "replace train_one_epoch",
    )

    old_chunk_print = '''    print(
        "Chunks: "
        f"positive={n_positive_chunks}, "
        f"negative={n_negative_chunks}, "
        f"hard={n_hard_negative_chunks}, "
        f"fallback={n_fallback_chunks}, "
        f"total={len(training_chunks)}"
    )
'''

    new_chunk_print = '''    event_batches = group_chunks_by_origin_event(
        training_chunks
    )

    print(
        "Chunks: "
        f"positive={n_positive_chunks}, "
        f"negative={n_negative_chunks}, "
        f"hard={n_hard_negative_chunks}, "
        f"fallback={n_fallback_chunks}, "
        f"total={len(training_chunks)}"
    )

    print(
        "Origin-event batches: "
        f"{len(event_batches)} "
        "(each: 1 positive + 3 negative chunks)"
    )
'''

    text = replace_once(
        text,
        old_chunk_print,
        new_chunk_print,
        "origin-event batch reporting",
    )

    old_header = '''    print("\\n===== SHARED R--R V4: POOLED EVENT-MATCHED TRAINING =====")
'''

    new_header = '''    print(
        "\\n===== SHARED R--R V4.2: "
        "ORIGIN-EVENT MIXED-BATCH TRAINING ====="
    )
'''

    text = replace_once(
        text,
        old_header,
        new_header,
        "run header",
    )

    old_training_line = '''    print("Training:          pooled across patients")
'''

    new_training_line = '''    print("Training:          pooled across patients")
    print("Update unit:       one complete origin event batch")
'''

    text = replace_once(
        text,
        old_training_line,
        new_training_line,
        "training description",
    )

    TARGET.write_text(text, encoding="utf-8")

    print(f"[OK] Source:  {SOURCE}")
    print(f"[OK] Created: {TARGET}")


if __name__ == "__main__":
    main()
