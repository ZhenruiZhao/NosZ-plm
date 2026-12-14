"""Production encoder and calibrated classifier."""
import json
from pathlib import Path
import re
import joblib
import numpy as np

ASSETS = Path(__file__).resolve().parents[2] / 'assets'

class Predictor:
    def __init__(self, encoder=None, batch_tokens=2048):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required by this production implementation')
        self.torch = torch
        self.batch_tokens = batch_tokens
        self.config = json.loads((ASSETS / 'config.json').read_text(encoding='utf-8'))
        self.fitted = joblib.load(ASSETS / 'model.joblib')
        source = str(encoder) if encoder else self.config['encoder']
        opts = {} if encoder else {'revision': self.config['revision']}
        self.tokenizer = AutoTokenizer.from_pretrained(source, **opts)
        self.encoder = AutoModel.from_pretrained(source, dtype=torch.float16, low_cpu_mem_usage=True, **opts).eval().to('cuda')

    def _forward(self, sequences):
        t = self.torch
        tokens = self.tokenizer(sequences, return_tensors='pt', padding=True, return_special_tokens_mask=True)
        mask = tokens.pop('attention_mask').bool()
        special = tokens.pop('special_tokens_mask').bool()
        inputs = {k: v.to('cuda') for k, v in tokens.items()}
        inputs['attention_mask'] = mask.to('cuda')
        try:
            with t.inference_mode():
                hidden = self.encoder(**inputs).last_hidden_state
        except t.cuda.OutOfMemoryError:
            del inputs
            t.cuda.empty_cache()
            if len(sequences) == 1:
                raise RuntimeError('GPU out of memory on one sequence') from None
            middle = len(sequences) // 2
            return self._forward(sequences[:middle]) + self._forward(sequences[middle:])
        result = []
        for i, sequence in enumerate(sequences):
            residues = hidden[i][(mask[i] & ~special[i]).to('cuda')]
            if len(residues) != len(sequence):
                raise RuntimeError('Tokenizer residue count mismatch')
            result.append(residues.float().mean(0).cpu().numpy())
        return result

    def predict(self, sequences):
        segments, owners, lengths = [], [], []
        for i, sequence in enumerate(sequences):
            sequence = re.sub('[BJOU]', 'X', sequence)
            for start in range(0, len(sequence), 1800):
                part = sequence[start:start + 1800]
                segments.append(part); owners.append(i); lengths.append(len(part))
        order = sorted(range(len(segments)), key=lambda i: (len(segments[i]), i))
        sums = np.zeros((len(sequences), 1152), dtype=np.float32)
        totals = np.zeros(len(sequences), dtype=int)
        pos = 0
        while pos < len(order):
            end = pos + 1
            while end < len(order) and (end-pos+1)*(len(segments[order[end]])+2) <= self.batch_tokens:
                end += 1
            batch = order[pos:end]
            for k, vector in zip(batch, self._forward([segments[i] for i in batch])):
                sums[owners[k]] += vector * lengths[k]; totals[owners[k]] += lengths[k]
            pos = end
        x = sums / totals[:, None]
        bundle = self.fitted['bundle']
        scores = bundle['classifier'].decision_function(bundle['scaler'].transform(x))
        probs = self.fitted['calibrator'].predict_proba(np.asarray(scores).reshape(-1, 1))[:, 1]
        norm = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        sims = norm @ self.fitted['positive_prototypes'].T
        return scores, probs, sims
