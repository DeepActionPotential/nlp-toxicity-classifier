import gradio as gr
import pandas as pd
from typing import Callable

def build_interface(predict_fn: Callable[[str], dict]) -> gr.Blocks:
    """
    predict_fn: callable that takes raw text -> dict from predict_toxicity()
    Returns: gr.Blocks app definition
    """
    with gr.Blocks(css="""
    .label-positive {color: #b91c1c; font-weight: 600;}   /* red-toned */
    .label-none {color: #065f46; font-weight: 500;}       /* green-toned */
    .prob-cell {font-family: monospace;}
    """) as demo:

        gr.Markdown(
            "# Toxic Comment Classification\n"
            "This demo uses a TF-IDF + Logistic Regression model to estimate how likely a comment "
            "belongs to different toxicity categories (toxic, obscene, insult, etc.).\n\n"
            "**Note:** This is an automated classifier trained on historical data. "
            "Treat the output as a signal, not a final moderation decision."
        )

        with gr.Row():
            with gr.Column(scale=2):
                user_input = gr.Textbox(
                    label="Input comment",
                    lines=6,
                    placeholder="Type or paste a comment here...",
                )
                classify_btn = gr.Button("Classify")

            with gr.Column(scale=3):
                summary_box = gr.Markdown(label="Summary")
                cleaned_text_box = gr.Textbox(
                    label="Normalized Text (model input)",
                    lines=4,
                    interactive=False
                )

        results_table = gr.Dataframe(
            headers=["label", "probability", "flagged"],
            datatype=["str", "number", "bool"],
            label="Per-label predictions",
            interactive=False,
            wrap=True,
            row_count=6,
            col_count=(3, "fixed"),
        )


        def on_classify(text):
            out = predict_fn(text)
            df = out["predictions_table"]
            return (
                f"**{out['summary']}**",
                out["cleaned_text"],
                df
            )

        classify_btn.click(
            fn=on_classify,
            inputs=[user_input],
            outputs=[summary_box, cleaned_text_box, results_table]
        )

        gr.Markdown(
            "### Notes\n"
            "- `probability` is the model's confidence for each label.\n"
            "- `flagged` is `1` if the probability passes a threshold (default 0.5 per label).\n"
            "- Some toxic content can be subtle or contextual, so false negatives happen. "
            "Rare categories (like threats) can also trigger false positives."
        )

    return demo
