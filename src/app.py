import gradio as gr
import faiss
import numpy as np
from PIL import Image

from config import INDEX_PATH, META_PATH, MODEL_ID, USE_FP16, TOP_K
from embedding import load_model, _extract_features
from io_utils import read_metadata_jsonl


class SearchApp:
    def __init__(self, index_path: str, meta_path: str, model_id: str):
        self.index = faiss.read_index(index_path)
        self.meta = read_metadata_jsonl(meta_path)
        self.model, self.processor, self.device = load_model(model_id, use_fp16=USE_FP16)

    def query(self, image: Image.Image, top_k: int):
        q = _extract_features(self.model, self.processor, [image.convert("RGB")], self.device)
        scores, idxs = self.index.search(q.astype(np.float32), top_k)
        gallery = []
        reports = []
        for rank, idx in enumerate(idxs[0].tolist()):
            if idx < 0 or idx >= len(self.meta):
                continue
            item = self.meta[idx]
            gallery.append((item.get("image_path", ""), f"{scores[0][rank]:.4f}"))
            reports.append(f"Top {rank+1} | score={scores[0][rank]:.4f}\n{item.get('report','')}")
        return gallery, "\n\n".join(reports)


def main():
    app = SearchApp(INDEX_PATH, META_PATH, MODEL_ID)
    with gr.Blocks(title="MedGemma Vision Search") as demo:
        gr.Markdown("# MedGemma Vision Search")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="输入影像")
                top_k = gr.Slider(1, 10, value=TOP_K, step=1, label="Top-K")
                run = gr.Button("检索")
            with gr.Column():
                gallery = gr.Gallery(label="相似病例", columns=3, height=360)
                report = gr.Textbox(label="报告摘要", lines=12)
        run.click(fn=app.query, inputs=[image, top_k], outputs=[gallery, report])
    demo.launch(share=False)


if __name__ == "__main__":
    main()
