import numpy as np
import tensorflow as tf
import cv2

class GradCAM:
    """
    GradCAM: Gradient-weighted Class Activation Mapping for CNN explainability.
    Generates heatmaps showing important image regions influencing predictions.
    """

    def __init__(self, model, last_conv_layer_name=None):
        """
        Args:
            model: Trained CNN model.
            last_conv_layer_name: Name of the last convolutional layer in the model. If None, auto-detect.
        """
        self.model = model
        self.last_conv_layer_name = last_conv_layer_name
        
        # Auto-detect the last convolutional layer if not provided
        if self.last_conv_layer_name is None:
            self.last_conv_layer_name = self._find_last_conv_layer()
        
        try:
            self.grad_model = tf.keras.models.Model(
                [model.inputs],
                [model.get_layer(self.last_conv_layer_name).output, model.output]
            )
        except Exception:
            # Fallback: use model output
            self.grad_model = None

    def _find_last_conv_layer(self):
        """Find the last convolutional layer in the model."""
        for layer in reversed(self.model.layers):
            if 'conv' in layer.__class__.__name__.lower():
                return layer.name
        return None

    def compute_heatmap(self, image_array, class_index=None):
        """Computes Grad-CAM heatmap."""
        if self.grad_model is None:
            return None
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self.grad_model(image_array)
            if class_index is None:
                class_index = tf.argmax(predictions[0])
            loss = predictions[:, class_index]

        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        heatmap = np.maximum(heatmap, 0)
        heatmap /= tf.math.reduce_max(heatmap)
        return heatmap.numpy()

    def overlay_heatmap(self, heatmap, original_image, alpha=0.4, colormap=cv2.COLORMAP_JET):
        """Overlays heatmap on original image."""
        if heatmap is None:
            return original_image
        heatmap = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, colormap)
        overlay = cv2.addWeighted(original_image, alpha, heatmap, 1 - alpha, 0)
        return overlay
    
    def compute_gradcam(self, image_batch):
        """Compute Grad-CAM heatmap (compatibility method)."""
        heatmap = self.compute_heatmap(image_batch)
        return heatmap, image_batch
    
    def visualize_gradcam(self, image, heatmap, alpha=0.4):
        """Visualize Grad-CAM overlay (compatibility method)."""
        return self.overlay_heatmap(heatmap, image, alpha)
