"""Screen protein FASTA sequences with the frozen NosZ classifier."""
import argparse
import csv
import re
from pathlib import Path
from .model import Predictor

def read_fasta(path):
    name, parts, seen = None, [], set()
    with path.open(encoding='utf-8-sig') as handle:
        for line in handle:
            if line.startswith('>'):
                if name is not None:
                    yield name, ''.join(parts)
                header = line[1:].split()
                if not header:
                    raise ValueError('Empty FASTA identifier')
                name = header[0]
                if name in seen:
                    raise ValueError(f'Duplicate FASTA identifier: {name}')
                seen.add(name); parts = []
            elif line.strip():
                if name is None:
                    raise ValueError('Sequence before first FASTA header')
                parts.append(''.join(line.split()).upper())
    if name is not None:
        yield name, ''.join(parts)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--encoder-dir', type=Path, help='Local copy of the pinned encoder revision')
    parser.add_argument('--batch-tokens', type=int, default=2048)
    parser.add_argument('--prototype-similarities', action='store_true')
    args = parser.parse_args()
    if args.batch_tokens < 1: parser.error('--batch-tokens must be positive')
    if args.input.resolve() == args.output.resolve(): parser.error('Input and output must differ')
    records = list(read_fasta(args.input))
    if not records: parser.error('Input FASTA contains no records')
    valid, rows = [], []
    for name, sequence in records:
        flags = []
        if sequence.endswith('*'):
            sequence = sequence[:-1]; flags.append('terminal_stop_removed')
        if re.search('[BJOU]', sequence): flags.append('ambiguous_BJOU_to_X')
        length = len(sequence)
        if length < 200 or length > 1199: flags.append('outside_training_length_range')
        if length > 1800: flags.append('windowed_embedding')
        invalid = not sequence or bool(re.search('[^ACDEFGHIKLMNPQRSTVWXYZBJOU]', sequence))
        row = {'seq_id': name, 'length': length, 'raw_score': '', 'calibrated_prob': '', 'tier': 'invalid' if invalid else '', 'flags': ';'.join(flags), 'novelty_review': 0}
        rows.append(row)
        if not invalid: valid.append((row, sequence))
    if valid:
        predictor = Predictor(args.encoder_dir, args.batch_tokens)
        # Bound memory for large inputs while keeping the same per-sequence computation.
        for start in range(0, len(valid), 500):
            group = valid[start:start+500]
            scores, probabilities, similarities = predictor.predict([seq for _, seq in group])
            for (row, _), score, prob, sim in zip(group, scores, probabilities, similarities):
                tier = 'high_score' if prob >= predictor.config['high_score'] else 'exploratory' if prob >= predictor.config['exploratory'] else 'low_score'
                row.update(raw_score=float(score), calibrated_prob=float(prob), tier=tier,
                           novelty_review=int(tier == 'high_score' and float(max(sim)) < predictor.fitted['novelty_cosine_threshold']))
                row.update(zip(('cladeI_cos','cladeII_cos','cladeIII_cos'), map(float, sim)))
    fields = ['seq_id','length','raw_score','calibrated_prob','tier','flags','novelty_review']
    if args.prototype_similarities: fields += ['cladeI_cos','cladeII_cos','cladeIII_cos']
    rows.sort(key=lambda r: (r['calibrated_prob'] == '', -r['calibrated_prob'] if r['calibrated_prob'] != '' else 0, -r['raw_score'] if r['raw_score'] != '' else 0, r['seq_id']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter='\t', extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    tmp.replace(args.output)
    print(f'Processed {len(rows)} sequences; scored {len(valid)}; invalid {len(rows)-len(valid)}.')
