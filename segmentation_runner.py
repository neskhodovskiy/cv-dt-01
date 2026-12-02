"""Resume segmentation at query boundaries and reuse query descriptors."""
import numpy as np

from research_semantic import downsample_labels


def run_segmentation(groups, model, segment, classes, norm, describe_graph, timed,
                     cache, key, progress, tqdm, masks=None, mask_size=128):
    """Score every group; with ``masks`` (a dict), also keep downsampled label maps.

    ``masks`` is filled with {image name: (label map, (height, width))}; the maps are
    stored in query checkpoints so a resumed run still has every mask.
    """
    scores = {model: [], model + ' + RAG': []}
    times = {model: [], model + ' + RAG': []}
    rag_times = []
    resumed = 0
    checkpoint_stage = f'{model}/queries/{key}'

    def histogram(mask):
        return norm(np.bincount(mask.ravel(), minlength=classes))

    def node_descriptor(path):
        mask = segment(path)
        return mask, histogram(mask)

    warmed = False
    for index, (query, candidates) in enumerate(tqdm(groups, desc=model)):
        count = len(candidates)
        row_key = str(index) if key is not None else None

        def validate(row):
            if masks is not None:
                if row['candidate_masks'].shape != (count, mask_size, mask_size) or \
                        row['query_mask'].shape != (mask_size, mask_size) or row['mask_hw'].shape != (count + 1, 2):
                    raise ValueError('invalid mask checkpoint')
            for name in ('nodes', 'graphs', 'node_seconds', 'graph_seconds', 'rag_seconds'):
                value = row[name]
                if value.shape != (count,) or not np.isfinite(value).all():
                    raise ValueError('invalid query checkpoint')
                if name.endswith('seconds') and (value < 0).any():
                    raise ValueError('negative query timing')

        row, _ = cache.load(checkpoint_stage, row_key, validate)
        if row is not None:
            resumed += 1
        else:
            if not warmed:
                # Warm up both descriptors, excluded from recorded timings.
                mask, _ = node_descriptor(query)
                describe_graph(mask, classes)
                warmed = True
            (qmask, qhist), query_s = timed(node_descriptor, query)
            qgraph, query_rag_s = timed(describe_graph, qmask, classes)
            row = {name: [] for name in ('nodes', 'graphs', 'node_seconds', 'graph_seconds', 'rag_seconds')}
            if masks is not None:
                row.update(query_mask=downsample_labels(qmask, mask_size), candidate_masks=[], mask_hw=[qmask.shape])
            for candidate in candidates:
                (cmask, chist), candidate_s = timed(node_descriptor, candidate)
                if masks is not None:
                    row['candidate_masks'].append(downsample_labels(cmask, mask_size))
                    row['mask_hw'].append(cmask.shape)
                cgraph, candidate_rag_s = timed(describe_graph, cmask, classes)
                node, node_s = timed(lambda: float(qhist @ chist))
                graph, graph_s = timed(lambda: node if not qgraph.any() and not cgraph.any()
                                       else (node + float(qgraph @ cgraph)) / 2)
                pure_s = query_s / count + candidate_s + node_s
                rag_s = query_rag_s / count + candidate_rag_s + graph_s
                row['nodes'].append(node)
                row['graphs'].append(graph)
                row['node_seconds'].append(pure_s)
                row['graph_seconds'].append(pure_s + rag_s)
                row['rag_seconds'].append(rag_s)
            row = {name: np.asarray(value) for name, value in row.items()}
            validate(row)
            cache.store(checkpoint_stage, row_key, row)
        if masks is not None:
            masks[query.name] = (row['query_mask'], tuple(int(v) for v in row['mask_hw'][0]))
            for candidate, mask, hw in zip(candidates, row['candidate_masks'], row['mask_hw'][1:]):
                masks[candidate.name] = (mask, tuple(int(v) for v in hw))
        scores[model].append(row['nodes'].tolist())
        scores[model + ' + RAG'].append(row['graphs'].tolist())
        times[model].extend(row['node_seconds'].tolist())
        times[model + ' + RAG'].extend(row['graph_seconds'].tolist())
        rag_times.extend(row['rag_seconds'].tolist())
        progress(scores, times, rag_times, resumed)
    return scores, times, rag_times, resumed
