import os
from pathlib import Path

import dill
import gradio as gr
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from ml_course_2026_project.transforms import *

n_valid = 2036

def load_resources(data_path: str, model_path: str, images_path: str) -> dict:
    
    df_transformed = pd.read_feather(data_path)

    # preprocess data
    df_processed, y, nas = process_df(df_transformed, y_field = 'active_power')

    n_train = int(len(df_processed) * 0.8)
    X_train, X_val = split_vals(df_processed, n_train)
    y_train, y_val = split_vals(y, n_train)


    with open(model_path, "rb") as file:
        model = dill.load(file)

    imgs = {}
    for img_file in os.listdir(images_path):
        if not img_file.lower().endswith((".jpg", ".jpeg")):
            continue
        code = int(img_file.split("_")[0])
        img = Image.open(os.path.join(images_path, img_file))
        imgs[code] = np.array(img)


    return {"X": X_val, "y": y_val, "model": model, "imgs": imgs}

def build_webui(config_path: str | Path) -> gr.Blocks:
    with open(config_path) as f:
        config = yaml.safe_load(f)
    res = load_resources(**config)

    def show_item(index):
        if index is None:
            return None, "", "", None
        index = int(index) - 1

        row = res["X"].values[index]

        desc_code = int(res["X"].iloc[index]["description"])
        img = res["imgs"].get(desc_code)

        pred_val = round(float(np.exp(res["model"].predict([row])[0])), 2)
        true_val = round(float(np.exp(res["y"][index])), 2)

        features = pd.DataFrame({"Feature": res["X"].columns, "Value": [str(v) for v in row]})
        return img, f"{pred_val} W", f"{true_val} W", features

    with gr.Blocks(title="Energy consumption prediction") as demo:
        gr.Markdown("# Select a sample")
        index = gr.Dropdown(
            choices=list(range(1, len(res["X"]) + 1)),
            value=None,
            label="Choose an index",
        )
        gr.Markdown("## Selected sample")
        image = gr.Image(label="Weather", interactive=False, height=400)
        with gr.Row():
            pred = gr.Textbox(label="Estimated energy consumption", interactive=False)
            gold = gr.Textbox(label="Real energy consumption", interactive=False)
        gr.Markdown("## Energy features")
        table = gr.Dataframe(interactive=False)

        index.change(show_item, index, [image, pred, gold, table])
    return demo

def run_webui(config_path: str | Path):
    build_webui(config_path).launch(footer_links=["settings"])