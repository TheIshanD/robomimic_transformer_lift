# gradcam.py
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.cm as cm
from torchvision import transforms

class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module, device=None):
        """
        model: your ResNet18Conv (should be in eval() mode for inference)
        target_layer: a convolutional layer object inside model to hook (e.g. model.layer4[1].conv2)
        device: 'cuda' or 'cpu' (optional)
        """
        self.model = model
        self.model.eval()
        self.device = device or next(model.parameters()).device
        self.target_layer = target_layer

        # placeholders for hooks
        self.activations = None  # forward activations (feature maps)
        self.gradients = None    # backward gradients wrt the activations

        # register hooks
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            # output shape: [B, C, H, W]
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            # grad_out is a tuple; grad_out[0] corresponds to gradients of output
            self.gradients = grad_out[0].detach()

        # attach hooks
        self.fwd_handle = self.target_layer.register_forward_hook(forward_hook)
        self.bwd_handle = self.target_layer.register_backward_hook(backward_hook)

    def remove_hooks(self):
        self.fwd_handle.remove()
        self.bwd_handle.remove()

    def __call__(self, input_tensor: torch.Tensor, target_class: int = None, preprocess_mean=(0.485,0.456,0.406), preprocess_std=(0.229,0.224,0.225)):
        """
        input_tensor: torch.Tensor of shape [1,3,H,W], already normalized the way the model expects
        target_class: index of the class to explain. If None, will use predicted class (argmax).
        returns: cam (H, W) numpy array in [0,1], and overlay_pil (PIL Image) if you want it saved/visualized.
        """
        assert input_tensor.dim() == 4 and input_tensor.size(0) == 1

        # forward pass
        input_tensor = input_tensor.to(self.device)
        self.model.zero_grad()
        output = self.model(input_tensor)  # [1, num_classes] or [1, C, ...] depending on model head

        # if multiple outputs dims, try to reduce to logits vector: assume classifier output is [1, num_classes]
        if output.dim() > 2:
            # flatten any spatial dims by global average pooling to logits (only if your model returns feature maps)
            output = output.flatten(1).mean(dim=1, keepdim=True)

        if target_class is None:
            target_class = int(output.argmax(dim=1).item())

        # scalar score for target class
        score = output[0, target_class]
        # backprop
        score.backward(retain_graph=True)

        # get gradients and activations
        gradients = self.gradients  # [1, C, Hf, Wf]
        activations = self.activations  # [1, C, Hf, Wf]
        if gradients is None or activations is None:
            raise RuntimeError("Hooks did not capture gradients or activations. Make sure target_layer is correct and model call passed through it.")

        # compute weights: global average pooling on gradients (spatial dims)
        # weights shape: [C]
        weights = gradients.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]

        # weighted combination: multiply act maps by weights and sum over channels
        weighted = (weights * activations).sum(dim=1, keepdim=True)  # [1, 1, Hf, Wf]
        cam = F.relu(weighted)  # remove negative values
        cam = cam.squeeze(0).squeeze(0).cpu().numpy()  # -> [Hf, Wf]

        # normalize cam to [0,1]
        cam -= cam.min()
        if cam.max() > 0:
            cam /= cam.max()

        # upsample cam to input image size
        _, _, H_in, W_in = input_tensor.shape
        cam_img = Image.fromarray(np.uint8(cm.jet(cam)[:, :, :3] * 255))  # Hf x Wf colored
        cam_img = cam_img.resize((W_in, H_in), resample=Image.BILINEAR)  # now same size as input

        # create overlay on original image (denormalize input tensor to uint8)
        input_img = input_tensor.detach().cpu().squeeze(0).clone()
        # denormalize
        mean = torch.tensor(preprocess_mean).view(3,1,1)
        std = torch.tensor(preprocess_std).view(3,1,1)
        input_img = input_img * std + mean  # now in [0,1] range (approx)
        input_img = input_img.clamp(0,1)
        input_np = (input_img.permute(1,2,0).numpy() * 255).astype(np.uint8)  # H x W x 3

        # convert to PIL
        orig_pil = Image.fromarray(input_np)

        # combine heatmap and original with alpha
        heatmap = np.array(cam_img).astype(np.float32)  # H x W x 3
        orig = np.array(orig_pil).astype(np.float32)
        alpha = 0.5
        overlay_np = (heatmap * alpha + orig * (1 - alpha)).astype(np.uint8)
        overlay_pil = Image.fromarray(overlay_np)

        # return grayscale cam (upsampled) and overlay PIL
        # also return cam upsampled as float array [0,1]
        cam_upsampled = np.array(Image.fromarray(np.uint8(cam*255)).resize((W_in, H_in), Image.BILINEAR)) / 255.0

        return cam_upsampled, overlay_pil

# Utility function to find a sensible default target layer for torchvision ResNet18-like models:
def get_resnet18_last_conv(model):
    """
    Typical last conv for torchvision resnet18 is model.layer4[1].conv2
    But depends on model architecture; adjust if necessary.
    """
    try:
        return model.layer4[1].conv2
    except Exception:
        # fallback: find the last nn.Conv2d module in model by traversing children
        last_conv = None
        for m in model.modules():
            import torch.nn as nn
            if isinstance(m, nn.Conv2d):
                last_conv = m
        if last_conv is None:
            raise RuntimeError("No Conv2d found in model.")
        return last_conv

# Example usage (call this from your script where you have the model and an input image tensor):
if __name__ == "__main__":
    # quick smoke test (requires a model + an image tensor)
    import torchvision.models as models
    from torchvision.transforms import Compose, Resize, ToTensor, Normalize

    # load a pretrained ResNet18 for demo; replace with your ResNet18Conv
    resnet = models.resnet18(pretrained=True)
    resnet.eval()

    # pick target layer
    target_layer = get_resnet18_last_conv(resnet)

    # create gradcam instance
    gradcam = GradCAM(resnet, target_layer)

    # load a sample PIL image path for demo
    img_pil = Image.open("example.jpg").convert("RGB")  # replace with your image
    preprocess = Compose([
        Resize((224,224)),
        ToTensor(),
        Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))
    ])
    inp = preprocess(img_pil).unsqueeze(0)  # [1,3,H,W]

    cam, overlay = gradcam(inp)
    overlay.save("gradcam_overlay.png")
    print("Saved gradcam_overlay.png")
    gradcam.remove_hooks()
