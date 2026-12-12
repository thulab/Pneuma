import torch
from torch import nn
import os
import timesfm


class Model(nn.Module):
    def __init__(self, configs):
        """
        patch_len: int, patch len for patch_embedding
        stride: int, stride for patch_embedding
        """
        super().__init__()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_path = os.environ.get("TIMESFM_MODEL_PATH", "google/timesfm-2.5-200m-pytorch")
        self.model = timesfm.TimesFM_2p5_200M_torch._from_pretrained(
            model_id=model_path,
            revision=None,
            cache_dir=None,
            local_files_only=os.path.isdir(model_path),
            token=None,
            config=None,
            torch_compile=False,
        )
        if hasattr(self.model, "to"):
            self.model.to(device)
        self.model.compile(
            timesfm.ForecastConfig(
                max_context=configs.seq_len,
                max_horizon=configs.pred_len,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )

        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        batch, context_len, channels = x_enc.shape
        flat_inputs = (
            x_enc.detach()
            .float()
            .permute(0, 2, 1)
            .reshape(batch * channels, context_len)
            .cpu()
            .numpy()
            .tolist()
        )
        output, _ = self.model.forecast(
            horizon=self.pred_len,
            inputs=flat_inputs,
        )
        output = torch.as_tensor(output, dtype=x_enc.dtype, device=x_enc.device)
        return output.reshape(batch, channels, self.pred_len).permute(0, 2, 1)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'zero_shot_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out
        return None
