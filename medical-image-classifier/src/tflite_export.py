"""
TensorFlow Lite export utility.

Usage:
  python src/tflite_export.py --model best_model.h5 --output model.tflite --quantize dynamic

Quantization options: none, dynamic, float16
"""

import argparse
import tensorflow as tf


def convert_to_tflite(model_path: str, output_path: str, quantize: str = "none") -> None:
    model = tf.keras.models.load_model(model_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if quantize == "dynamic":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    elif quantize == "float16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]

    tflite_model = converter.convert()
    with open(output_path, "wb") as f:
        f.write(tflite_model)
    print(f"Saved TFLite model to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="best_model.h5")
    parser.add_argument("--output", default="model.tflite")
    parser.add_argument("--quantize", choices=["none", "dynamic", "float16"], default="none")
    args = parser.parse_args()

    convert_to_tflite(args.model, args.output, args.quantize)


if __name__ == "__main__":
    main()



