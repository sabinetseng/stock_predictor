"""
Celery 非同步訓練任務。

透過 Channel Layer 即時推送進度到 WebSocket。
"""
import json
import logging
import os
import pandas as pd
from celery import shared_task
from channels.layers import get_channel_layer
from asgiref.sync import async_to_sync

logger = logging.getLogger(__name__)

def _send_progress(stock_code: str, data: dict):
    channel_layer = get_channel_layer()
    if channel_layer:
        async_to_sync(channel_layer.group_send)(
            f"training_{stock_code}",
            {"type": "training_progress", "data": data}
        )

def _send_complete(stock_code: str, data: dict):
    channel_layer = get_channel_layer()
    if channel_layer:
        async_to_sync(channel_layer.group_send)(
            f"training_{stock_code}",
            {"type": "training_complete", "data": data}
        )

def _send_error(stock_code: str, data: dict):
    channel_layer = get_channel_layer()
    if channel_layer:
        async_to_sync(channel_layer.group_send)(
            f"training_{stock_code}",
            {"type": "training_error", "data": data}
        )


@shared_task(bind=True, max_retries=0, acks_late=True)
def train_tft_task(self, stock_code: str, model_params: dict,
                   train_data_json: str, val_data_json: str, feature_cols: list):
    """
    非同步 TFT 訓練任務。
    """
    task_id = self.request.id
    logger.info(f"[Task {task_id}] 開始 TFT 訓練: {stock_code}")

    _send_progress(stock_code, {
        "type": "started",
        "task_id": task_id,
        "message": "訓練任務已啟動，正在準備資料..."
    })

    try:
        import pandas as pd
        import torch
        from apps.stocks.tft_model import TFTClassifier

        train_df = pd.read_json(train_data_json, orient="records")
        val_df = pd.read_json(val_data_json, orient="records")

        for df in [train_df, val_df]:
            if "trade_date" in df.columns:
                df["trade_date"] = pd.to_datetime(df["trade_date"])

        logger.info(f"[Task {self.request.id}] 資料載入完成: train={len(train_df)}, val={len(val_df)}")

        _send_progress(stock_code, {
            "type": "data_ready",
            "train_size": len(train_df),
            "val_size": len(val_df),
            "message": "資料準備完成，開始訓練..."
        })

        model = TFTClassifier(
            seq_len=model_params.get("seq_len", 30),
            d_model=model_params.get("d_model", 32),
            n_heads=model_params.get("n_heads", 4),
            num_layers=model_params.get("num_layers", 2),
            dropout=model_params.get("dropout", 0.1),
            learning_rate=model_params.get("learning_rate", 0.003),
            epochs=model_params.get("epochs", 30),
            batch_size=model_params.get("batch_size", 128),
            random_state=model_params.get("random_state", 42),
            progress_callback=lambda e, t, l, v: _send_progress(stock_code, {
                "type": "progress",
                "epoch": e,
                "total": t,
                "loss": round(l, 6),
                "val_auc": round(v, 6) if v else 0,
                "message": f"Epoch {e}/{t} - Loss: {l:.4f}"
            }),
            early_stopping_patience=model_params.get("early_stopping_patience", 5),
            max_seconds=model_params.get("max_seconds", None),
        )

        _send_progress(stock_code, {
            "type": "training",
            "epoch": 0,
            "total": model_params.get("epochs", 30),
            "message": "開始訓練..."
        })

        model.fit_frame(train_df, val_df, feature_cols)

        from apps.stocks.model_artifacts import save_model_artifact
        model_version = f"v-tft-{stock_code}-{pd.Timestamp.now().strftime('%Y%m%d%H%M')}"

        artifact_path = save_model_artifact(
            model=model,
            stock_code=stock_code,
            model_type="tft",
            model_version=model_version,
            hyperparams=model_params,
            feature_cols=feature_cols,
            task_id=task_id
        )

        _send_complete(stock_code, {
            "type": "complete",
            "model_version": model_version,
            "artifact_path": artifact_path,
            "message": f"訓練完成！模型版本：{model_version}"
        })

        logger.info(f"[Task {task_id}] 訓練完成: {model_version}")
        return {"success": True, "model_version": model_version, "artifact_path": artifact_path}

    except Exception as e:
        logger.exception(f"[Task {task_id}] 訓練失敗: {e}")
        _send_error(stock_code, {
            "type": "error",
            "message": str(e),
            "task_id": task_id
        })
        raise


@shared_task(bind=True)
def train_tft_sync(self, stock_code, model_params, train_data_json, val_data_json, feature_cols):
    return train_tft_task(stock_code, model_params, train_data_json, val_data_json)
