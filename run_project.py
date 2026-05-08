import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

try:
    from PIL import Image  # noqa: F401
    from tensorflow.keras import applications
    from tensorflow.keras.layers import Dense, Dropout, Flatten, LeakyReLU
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import RMSprop
    from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array, load_img
    from tensorflow.keras.utils import to_categorical
except Exception as exc:
    raise ImportError(
        "Required packages are missing. Install with: pip install tensorflow scikit-learn numpy Pillow"
    ) from exc


IMAGE_SIZE = (224, 224)
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 7
CLASS_ALIASES = {
    "squirels": "squirells"
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified runner for animal image classification project."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Base data directory")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"), help="Directory for outputs")
    parser.add_argument(
        "--mode",
        choices=["full", "extract", "train", "evaluate", "predict"],
        default="full",
        help="Pipeline mode",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--image", type=Path, default=None, help="Image path for prediction")
    parser.add_argument("--reuse-bottlenecks", action="store_true", help="Reuse saved bottleneck .npy files if present")
    return parser.parse_args()


def canonical_name(class_name: str) -> str:
    cleaned = class_name.strip().lower()
    return CLASS_ALIASES.get(cleaned, cleaned)


def discover_train_classes(train_dir: Path) -> List[str]:
    classes = sorted([p.name for p in train_dir.iterdir() if p.is_dir()])
    if not classes:
        raise FileNotFoundError(f"No class folders found in {train_dir}")
    return classes


def build_feature_extractor():
    return applications.VGG16(include_top=False, weights="imagenet", input_shape=(224, 224, 3))


def make_generator(split_dir: Path, datagen: ImageDataGenerator, batch_size: int):
    if not split_dir.exists():
        raise FileNotFoundError(f"Missing split directory: {split_dir}")

    return datagen.flow_from_directory(
        str(split_dir),
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="sparse",
        shuffle=False,
    )


def relabel_to_train_space(
    labels: np.ndarray,
    split_class_indices: Dict[str, int],
    train_class_to_idx: Dict[str, int],
) -> np.ndarray:
    idx_to_split_class = {idx: name for name, idx in split_class_indices.items()}
    converted = []

    for idx in labels.astype(int):
        raw_name = idx_to_split_class[idx]
        canon = canonical_name(raw_name)
        if canon not in train_class_to_idx:
            raise ValueError(
                f"Split class '{raw_name}' (canonical: '{canon}') is not present in train classes {list(train_class_to_idx.keys())}"
            )
        converted.append(train_class_to_idx[canon])

    return np.array(converted, dtype=np.int32)


def extract_bottlenecks_for_split(
    split_dir: Path,
    split_name: str,
    datagen: ImageDataGenerator,
    feature_extractor,
    batch_size: int,
    artifacts_dir: Path,
    train_class_to_idx: Dict[str, int],
    reuse: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    bottleneck_path = artifacts_dir / f"bottleneck_features_{split_name}.npy"
    labels_path = artifacts_dir / f"labels_{split_name}.npy"

    if reuse and bottleneck_path.exists() and labels_path.exists():
        print(f"[INFO] Reusing cached artifacts for {split_name}")
        return np.load(bottleneck_path), np.load(labels_path)

    generator = make_generator(split_dir, datagen, batch_size)
    steps = int(math.ceil(generator.samples / float(batch_size)))
    features = feature_extractor.predict(generator, steps=steps, verbose=1)
    features = features[: generator.samples]

    labels = relabel_to_train_space(generator.classes, generator.class_indices, train_class_to_idx)

    np.save(bottleneck_path, features)
    np.save(labels_path, labels)
    print(f"[INFO] Saved {split_name} bottlenecks: {bottleneck_path}")
    return features, labels


def build_head_model(input_shape: Tuple[int, ...], num_classes: int):
    model = Sequential()
    model.add(Flatten(input_shape=input_shape))
    model.add(Dense(100))
    model.add(LeakyReLU(negative_slope=0.3))
    model.add(Dropout(0.5))
    model.add(Dense(50))
    model.add(LeakyReLU(negative_slope=0.3))
    model.add(Dropout(0.3))
    model.add(Dense(num_classes, activation="softmax"))
    model.compile(
        loss="categorical_crossentropy",
        optimizer=RMSprop(learning_rate=1e-4),
        metrics=["accuracy"],
    )
    return model


def save_class_names(class_names: List[str], artifacts_dir: Path):
    path = artifacts_dir / "class_names.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(class_names, fh, indent=2)


def load_class_names(artifacts_dir: Path) -> List[str]:
    path = artifacts_dir / "class_names.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing class names file: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def train_head_model(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    num_classes: int,
    epochs: int,
    batch_size: int,
    artifacts_dir: Path,
):
    model = build_head_model(train_features.shape[1:], num_classes)

    y_train = to_categorical(train_labels, num_classes=num_classes)
    y_val = to_categorical(val_labels, num_classes=num_classes)

    model.fit(
        train_features,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(val_features, y_val),
        verbose=1,
    )

    weights_path = artifacts_dir / "bottleneck_fc_model.weights.h5"
    model.save_weights(weights_path)
    print(f"[INFO] Saved model weights: {weights_path}")
    return model


def load_trained_head(artifacts_dir: Path, input_shape: Tuple[int, ...], num_classes: int):
    weights_path = artifacts_dir / "bottleneck_fc_model.weights.h5"
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing trained weights: {weights_path}")

    model = build_head_model(input_shape, num_classes)
    model.load_weights(weights_path)
    return model


def get_saved_input_shape(artifacts_dir: Path) -> Tuple[int, ...]:
    train_bottleneck_path = artifacts_dir / "bottleneck_features_train.npy"
    if not train_bottleneck_path.exists():
        raise FileNotFoundError(
            f"Missing train bottleneck features for shape inference: {train_bottleneck_path}"
        )

    train_bottleneck = np.load(train_bottleneck_path)
    return tuple(train_bottleneck.shape[1:])


def prompt_for_image_path() -> Path:
    raw = input("Enter image path to classify: ").strip().strip('"').strip("'")
    if not raw:
        raise ValueError("Image path cannot be empty.")
    return Path(raw)


def evaluate_model(model, test_features: np.ndarray, test_labels: np.ndarray, class_names: List[str]):
    y_test = to_categorical(test_labels, num_classes=len(class_names))
    loss, acc = model.evaluate(test_features, y_test, verbose=1)
    probs = model.predict(test_features, verbose=0)
    pred_indices = np.argmax(probs, axis=1)

    print(f"[RESULT] Test accuracy: {acc * 100:.2f}%")
    print(f"[RESULT] Test loss: {loss:.4f}")
    print("\n[REPORT] Classification report")
    print(classification_report(test_labels, pred_indices, target_names=class_names, zero_division=0))

    cm = confusion_matrix(test_labels, pred_indices)
    print("[REPORT] Confusion matrix")
    print(cm)


def predict_single_image(model, feature_extractor, image_path: Path, class_names: List[str]):
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = load_img(str(image_path), target_size=IMAGE_SIZE)
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image /= 255.0

    bottleneck = feature_extractor.predict(image, verbose=0)
    probs = model.predict(bottleneck, verbose=0)[0]

    top_idx = int(np.argmax(probs))
    print("\n[REPORT] Prediction probabilities")
    for index, class_name in enumerate(class_names):
        print(f"- {class_name}: {probs[index] * 100:.2f}%")
    print(f"\n[RESULT] Predicted class: {class_names[top_idx]}")


def main():
    args = parse_args()

    train_dir = args.data_dir / "train"
    validation_dir = args.data_dir / "validation"
    test_dir = args.data_dir / "test"

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_classes_raw = discover_train_classes(train_dir)
    canonical_train = [canonical_name(name) for name in train_classes_raw]

    if len(set(canonical_train)) != len(canonical_train):
        raise ValueError("Canonicalized train class names are duplicated. Check class folder names.")

    train_class_to_idx = {name: idx for idx, name in enumerate(canonical_train)}
    class_names = canonical_train
    save_class_names(class_names, args.artifacts_dir)

    datagen = ImageDataGenerator(rescale=1.0 / 255.0)
    feature_extractor = build_feature_extractor()

    train_features = None
    train_labels = None
    val_features = None
    val_labels = None
    test_features = None
    test_labels = None

    if args.mode in {"full", "extract", "train", "evaluate"}:
        train_features, train_labels = extract_bottlenecks_for_split(
            train_dir,
            "train",
            datagen,
            feature_extractor,
            args.batch_size,
            args.artifacts_dir,
            train_class_to_idx,
            args.reuse_bottlenecks,
        )

        val_features, val_labels = extract_bottlenecks_for_split(
            validation_dir,
            "validation",
            datagen,
            feature_extractor,
            args.batch_size,
            args.artifacts_dir,
            train_class_to_idx,
            args.reuse_bottlenecks,
        )

        test_features, test_labels = extract_bottlenecks_for_split(
            test_dir,
            "test",
            datagen,
            feature_extractor,
            args.batch_size,
            args.artifacts_dir,
            train_class_to_idx,
            args.reuse_bottlenecks,
        )

    model = None

    if args.mode in {"full", "train"}:
        model = train_head_model(
            train_features,
            train_labels,
            val_features,
            val_labels,
            num_classes=len(class_names),
            epochs=args.epochs,
            batch_size=args.batch_size,
            artifacts_dir=args.artifacts_dir,
        )
    elif args.mode == "evaluate":
        class_names = load_class_names(args.artifacts_dir)
        input_shape = train_features.shape[1:] if train_features is not None else get_saved_input_shape(args.artifacts_dir)
        model = load_trained_head(args.artifacts_dir, input_shape=input_shape, num_classes=len(class_names))

    if args.mode in {"full", "evaluate"}:
        evaluate_model(model, test_features, test_labels, class_names)

    if args.mode == "predict" or args.image is not None:
        image_path = args.image if args.image is not None else prompt_for_image_path()

        if args.mode == "predict":
            class_names = load_class_names(args.artifacts_dir)
            input_shape = get_saved_input_shape(args.artifacts_dir)
            model = load_trained_head(
                args.artifacts_dir,
                input_shape=input_shape,
                num_classes=len(class_names),
            )

        predict_single_image(model, feature_extractor, image_path, class_names)


if __name__ == "__main__":
    main()
