"""Offline audit of the example receipts. Run with Python 3.12 and assertions enabled."""
import json
from build import HERE, build, read


def audit():
    assert __debug__
    data = build()
    for mode in ('swap', 'training', 'mask', 'read'):
        r = json.loads((HERE / f'test-{mode}.json').read_text())
        assert r['mode'] == mode and r['stage'] == 'complete'
        b = r['checkpoint']['tokens_b']
        main = read(f'main/{b}.json')
        assert r['checkpoint'] == main['point'] and r['tokenizer'] == main['tokenizer']
        assert r['seed'] == 42 and r['call'].startswith('fc-')
        assert r['gpu_input'].startswith('in-') and 'A100' in r['gpu']
        assert len(r['prompts']) == len(r['input_ids'])
        print(r['run'], mode, r['call'], f"{r['seconds']:.3f} s")
        if mode == 'training':
            assert r['article'] == 'custom'
            assert [row['condition'] for row in r['clean']] == ['full', 'wall', 'edit', 'swap', 'plain']
            for row, prompt in zip(r['clean'], r['prompts'], strict=True):
                assert prompt == row['prompt'] == r['prompts'][-1] + data['ends'][row['condition']]
                assert 0 < len(row['ids']) <= 24
            print('  custom input, five endings, no archived comparison')
            continue
        assert r['article'] == data['articles'][0]['id'] == 'D001'
        assert r['prompts'] == [data['articles'][0]['context'] + data['ends'][c] for c in ('full', 'wall')]
        if mode == 'read':
            for metric, rows in data['traces'][b].items():
                saved = rows[0][r['layer']]
                delta = r['values'][metric] - saved
                print(f'  {metric}: saved {saved:.7f}, difference {delta:+.7g}')
                assert abs(delta) < .002
            continue
        if mode == 'mask':
            assert r['neurons'] == data['masks'][r['key']]
        file = f'early/{b}.json' if mode == 'swap' else 'mask_replay.json'
        archive = {(row['condition'], row['key']): row for row in read(file)['outputs']
                   if row['id'] == r['article'] and row.get('pair', 'wall') == 'wall'}
        for group, key in [('clean', 'clean'), ('changed', r['key'])]:
            for row, prompt in zip(r[group], r['prompts'], strict=True):
                expected = archive[row['condition'], key]
                assert row['prompt'] == prompt == expected['prompt']
                assert row['text'] == expected['text'] and row['ids'] == expected['ids']
        print('  all four prompts, generated token sequences and texts match')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O to activate checks')
    audit()
