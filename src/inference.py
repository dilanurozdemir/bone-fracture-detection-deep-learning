import argparse
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import torch.nn.functional as F
from PIL import Image
from .model import load_model, MODEL_NAMES
from .preprocessing import val_test_transforms, class_names

class GradCAM:
    """
    Hedef konvolüsyon katmanının forward aktivasyonlarını ve backward gradyanlarını
    yakalayarak dinamik sınıf hedefli Grad-CAM ısı haritası üretir.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None

        self.forward_hook = self.target_layer.register_forward_hook(self._save_activation)
        self.backward_hook = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        if grad_output[0] is not None:
            self.gradients = grad_output[0].detach()
        elif grad_input[0] is not None:
            self.gradients = grad_input[0].detach()

    def generate(self, input_tensor, target_class=None):
        """
        input_tensor: (1, C, H, W) boyutunda tek görüntü tensörü
        target_class: Açıklanmak istenen sınıf (0: kırık değil, 1: Kırık). None ise modelin en yüksek tahminine odaklanır.
        Dönüş: (H, W) boyutunda [0, 1] aralığında normalize ısı haritası
        """
        self.model.eval()
        self.model.zero_grad()

        input_tensor = input_tensor.clone().detach().requires_grad_(True)

        with torch.enable_grad():
            output = self.model(input_tensor) # Ham logit (1, 1)

            # İkili sınıflandırma (Binary) durumunda tek logit çıkışımız var:
            # Logit > 0 ise sınıf 1 (kırık), Logit <= 0 ise sınıf 0 (kırık değil) kararı verilir.
            # Sınıf 0'ı açıklamak için logit değerini negatifleştirerek maksimize ediyoruz.
            if target_class == 0:
                score = -output.squeeze()
            else:
                score = output.squeeze()

            score.backward()

        if self.gradients is None:
            raise RuntimeError("Gradyanlar yakalanamadı. Lütfen doğru hedef katmanı seçtiğinizden emin olun.")

        # Kanal ağırlıkları: gradyanların uzamsal ortalaması
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze(0)
        cam = F.relu(cam)

        cam = cam.unsqueeze(0).unsqueeze(0)
        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False
        ).squeeze().cpu().numpy()

        if cam.max() - cam.min() > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        return cam

    def remove_hooks(self):
        self.forward_hook.remove()
        self.backward_hook.remove()

def denormalize_image(tensor_img, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """Normalize edilmiş tensörü [0, 1] aralığında RGB numpy görüntüsüne çevirir."""
    img = tensor_img.detach().cpu().numpy().transpose(1, 2, 0)
    mean_arr = np.array(mean).reshape(1, 1, 3)
    std_arr = np.array(std).reshape(1, 1, 3)
    return np.clip((img * std_arr) + mean_arr, 0.0, 1.0)

def get_bbox_from_heatmap(heatmap, threshold=0.80):
    """
    Isı haritasındaki en yoğun bölgeyi bulur ve sınırlayıcı kutu koordinatlarını döner.
    Eşik değerini (threshold) yüksek tutarak kutunun doğrudan kırık bölgesine odaklanmasını sağlıyoruz.
    """
    mask = (heatmap >= threshold).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)
    return x, y, w, h

def main():
    p=argparse.ArgumentParser(); p.add_argument('--image',required=True); p.add_argument('--model',choices=MODEL_NAMES,default='resnet50'); p.add_argument('--weights',required=True); p.add_argument('--gradcam',action='store_true'); p.add_argument('--output',default='gradcam.png')
    a=p.parse_args(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=load_model(a.model,a.weights,device)
    x=val_test_transforms(Image.open(a.image).convert('RGB')).unsqueeze(0).to(device)
    with torch.no_grad(): score=torch.sigmoid(model(x)).item()
    pred=int(score>=.5); print(class_names[pred], 'fractured score:',score)
    if a.gradcam:
        if not a.model.startswith('resnet'): p.error('Grad-CAM bu komutta ResNet modelleri için desteklenir.')
        cam=GradCAM(model,model.layer4[-1])
        try: heat=cam.generate(x,pred)
        finally: cam.remove_hooks()
        img=denormalize_image(x[0]); fig,ax=plt.subplots(1,3,figsize=(12,4))
        ax[0].imshow(img); ax[1].imshow(heat,cmap='jet',vmin=0,vmax=1)
        ax[2].imshow(np.clip(.6*img+.4*plt.cm.jet(heat)[:,:,:3],0,1))
        box=get_bbox_from_heatmap(heat)
        if pred and box:
            x0,y0,w,h=box; ax[2].add_patch(plt.Rectangle((x0,y0),w,h,fill=False,edgecolor='red'))
        for axis in ax: axis.axis('off')
        fig.savefig(a.output,dpi=200,bbox_inches='tight'); plt.close(fig)
if __name__=='__main__': main()
