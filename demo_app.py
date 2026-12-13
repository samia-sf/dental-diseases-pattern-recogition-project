"""Dental panoramic X-ray demo (research prototype, NOT a medical device).

Usage:
    pip install ultralytics gradio            # + segmentation-models-pytorch for the optional U-Net tab
    python demo_app.py --weights best.pt [--seg-ckpt Unet_resnet34_best.pt --seg-arch Unet --seg-encoder resnet34] [--share]
"""
import argparse
import numpy as np
import cv2
import pandas as pd

NAMES = ["Caries", "Crown", "Filling", "Implant", "Malaligned", "Mandibular Canal", "Missing teeth",
         "Periapical lesion", "Retained root", "Root Canal Treatment", "Root Piece", "Impacted tooth",
         "Maxillary sinus", "Bone Loss", "Fracture teeth", "Permanent Teeth", "Supra Eruption", "TAD",
         "Abutment", "Attrition", "Bone defect", "Gingival former", "Metal band", "Orthodontic brackets",
         "Permanent retainer", "Post-core", "Plating", "Wire", "Cyst", "Root resorption", "Primary teeth"]
EVAL_IDS = [0, 1, 2, 3, 5, 6, 7, 9, 10, 11, 12, 13, 25, 27, 30]       # the 15 classes that can be evaluated reliably


def make_palette(n=len(NAMES)):
    import colorsys
    cols = []
    for i in range(n):
        r, g, b = colorsys.hsv_to_rgb((i * 0.61803) % 1.0, 0.75 if i % 2 == 0 else 0.95, 1.0 if i % 3 else 0.85)
        cols.append((int(r * 255), int(g * 255), int(b * 255)))
    return cols


PALETTE = make_palette()


def draw_results(img_rgb, polys, boxes, cls, conf, alpha=0.45, show_boxes=True, show_labels=True):
    """img_rgb: (H,W,3) uint8. polys: list of (n,2) arrays or None (original pixel coordinates). Returns an annotated RGB image."""
    base = img_rgb.copy()
    overlay = base.copy()
    for poly, c in zip(polys, cls):
        if poly is not None and len(poly) >= 3:
            cv2.fillPoly(overlay, [np.round(poly).astype(np.int32)], PALETTE[int(c)])
    out = cv2.addWeighted(overlay, alpha, base, 1 - alpha, 0)
    scale = max(out.shape[:2]) / 1000.0
    for box, c, p in zip(boxes, cls, conf):
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        col = PALETTE[int(c)]
        if show_boxes:
            cv2.rectangle(out, (x0, y0), (x1, y1), col, max(1, int(2 * scale)))
        if show_labels:
            txt = f"{NAMES[int(c)]} {p:.2f}"
            cv2.putText(out, txt, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * max(scale, 0.8), (255, 255, 255), max(1, int(2 * scale)) + 2, cv2.LINE_AA)
            cv2.putText(out, txt, (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * max(scale, 0.8), col, max(1, int(scale)), cv2.LINE_AA)
    return out


def detect(model, image, conf=0.25, iou=0.7, only_evaluable=True, show_boxes=True, show_labels=True, imgsz=960):
    """Run the YOLO segmentation model on one RGB image. Returns (annotated image, detections table, text summary)."""
    if image is None:
        return None, pd.DataFrame(), "Upload a panoramic X-ray."
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    img = img[..., :3].astype(np.uint8)
    r = model.predict(img[..., ::-1], imgsz=imgsz, conf=float(conf), iou=float(iou), verbose=False)[0]      # Ultralytics expects BGR arrays
    cls = r.boxes.cls.cpu().numpy().astype(int) if r.boxes is not None else np.zeros(0, int)
    confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
    boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
    polys = list(r.masks.xy) if getattr(r, "masks", None) is not None else [None] * len(cls)
    keep = np.array([c in EVAL_IDS for c in cls], bool) if only_evaluable else np.ones(len(cls), bool)
    idx = np.where(keep)[0]
    out = draw_results(img, [polys[i] for i in idx], boxes[idx], cls[idx], confs[idx], show_boxes=show_boxes, show_labels=show_labels)
    table = pd.DataFrame({"class": [NAMES[c] for c in cls[idx]], "confidence": np.round(confs[idx], 3),
                          "x1": boxes[idx, 0].round(0), "y1": boxes[idx, 1].round(0), "x2": boxes[idx, 2].round(0), "y2": boxes[idx, 3].round(0)})
    table = table.sort_values("confidence", ascending=False).reset_index(drop=True)
    counts = table["class"].value_counts().to_dict()
    summary = f"{len(table)} findings above confidence {conf:.2f}: " + (", ".join(f"{k} x{v}" for k, v in counts.items()) if counts else "none")
    return out, table, summary


def load_seg_model(ckpt, arch="Unet", encoder="resnet34", device=None):
    import torch
    import segmentation_models_pytorch as smp
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = getattr(smp, arch)(encoder_name=encoder, encoder_weights=None, in_channels=3, classes=len(EVAL_IDS))
    net.load_state_dict(torch.load(ckpt, map_location=device))
    return net.to(device).eval(), device


def segment(seg, image, threshold=0.5, size=640):
    """Dense U-Net-type prediction (15 evaluable classes, multi-label). Returns a colour overlay at the original resolution."""
    if image is None or seg is None:
        return None
    import torch
    net, device = seg
    img = np.asarray(image)
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    img = img[..., :3].astype(np.uint8)
    H, W = img.shape[:2]
    x = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA if max(H, W) > size else cv2.INTER_LINEAR)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1) * 255
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1) * 255
    with torch.no_grad():
        t = (torch.from_numpy(x).to(device).permute(2, 0, 1)[None].float() - mean) / std
        p = torch.sigmoid(net(t))[0].cpu().numpy()
    out = img.astype(np.float32).copy()
    for k, c in enumerate(EVAL_IDS):
        m = cv2.resize((p[k] > threshold).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        if m.any():
            out[m] = 0.45 * out[m] + 0.55 * np.array(PALETTE[c], np.float32)
    return out.clip(0, 255).astype(np.uint8)


def build_demo(weights, seg_ckpt=None, seg_arch="Unet", seg_encoder="resnet34"):
    import gradio as gr
    from ultralytics import YOLO
    model = YOLO(weights)
    seg = load_seg_model(seg_ckpt, seg_arch, seg_encoder) if seg_ckpt else None
    legend = " ".join(f"<span style='background:rgb{PALETTE[c]};padding:2px 6px;margin:2px;border-radius:4px;display:inline-block'>{NAMES[c]}</span>" for c in EVAL_IDS)
    with gr.Blocks(title="Dental X-ray findings") as demo:
        gr.Markdown("# Dental panoramic X-ray: detection and segmentation of findings\n"
                    "Research prototype for a university project (Pattern Recognition, UMBB). **Not a medical device: do not use for diagnosis.**")
        gr.HTML(legend)
        with gr.Tab("YOLO (instances)"):
            with gr.Row():
                with gr.Column():
                    inp = gr.Image(type="numpy", label="Panoramic X-ray")
                    conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold")
                    iou = gr.Slider(0.3, 0.9, value=0.7, step=0.05, label="NMS IoU")
                    only = gr.Checkbox(value=True, label="Only the 15 reliably evaluated classes")
                    boxes = gr.Checkbox(value=True, label="Show boxes")
                    labels = gr.Checkbox(value=True, label="Show labels")
                    btn = gr.Button("Detect", variant="primary")
                with gr.Column():
                    out_img = gr.Image(label="Result")
                    txt = gr.Textbox(label="Summary")
                    tbl = gr.Dataframe(label="Findings")
            btn.click(lambda im, c, i, o, b, l: detect(model, im, c, i, o, b, l), [inp, conf, iou, only, boxes, labels], [out_img, tbl, txt])
        if seg is not None:
            with gr.Tab(f"{seg_arch} (dense, colour map)"):
                with gr.Row():
                    inp2 = gr.Image(type="numpy", label="Panoramic X-ray")
                    out2 = gr.Image(label="Pixel-wise prediction")
                thr = gr.Slider(0.1, 0.9, value=0.5, step=0.05, label="Probability threshold")
                gr.Button("Segment", variant="primary").click(lambda im, t: segment(seg, im, t), [inp2, thr], out2)
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="YOLO weights (best.pt)")
    ap.add_argument("--seg-ckpt", default=None, help="optional U-Net-type checkpoint of notebook 11")
    ap.add_argument("--seg-arch", default="Unet")
    ap.add_argument("--seg-encoder", default="resnet34")
    ap.add_argument("--share", action="store_true", help="public temporary link")
    a = ap.parse_args()
    build_demo(a.weights, a.seg_ckpt, a.seg_arch, a.seg_encoder).launch(share=a.share)
