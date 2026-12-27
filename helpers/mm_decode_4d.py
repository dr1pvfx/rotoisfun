"""Run a single 4DAnything clip on a memory-constrained CUDA worker."""

import runpy

import torch


def torch_neighbors(pts, nodes, k):
    # Some local builds of PyTorch3D supply transforms but lack CUDA KNN.
    # Bound the distance matrix to 32 MiB while retaining all candidate nodes.
    rows = max(1, (8 * 1024**2) // len(nodes))
    distances, indices = [], []
    for block in pts.float().split(rows):
        matrix = torch.cdist(
            block, nodes.float(), compute_mode="donot_use_mm_for_euclid_dist"
        )
        values, ids = matrix.topk(k, largest=False, sorted=True)
        distances.append(values)
        indices.append(ids)
    return torch.cat(distances).to(pts.dtype), torch.cat(indices)


def main():
    from anything4d.model import decoder4d
    from anything4d.pipeline.video_to_4d import VideoTo4DPipeline

    # Upstream instantiates this class by name in Hydra. These hooks live only
    # in this one-clip process. Preserve the full temporal context and precision.
    condition = VideoTo4DPipeline.get_condition_input
    sample = VideoTo4DPipeline.sample_slat

    def condition_once(self, encoder, *args, **kwargs):
        result = condition(self, encoder, *args, **kwargs)
        if encoder is not None:
            encoder.cpu()
        torch.cuda.empty_cache()
        return result

    def appearance(self, *args, **kwargs):
        # The sparse latent stage receives the coordinates from the finished
        # shape pass. Neither shape network is used again for this clip.
        self.models["ss_generator"].cpu()
        self.models["ss_decoder"].cpu()
        torch.cuda.empty_cache()
        return sample(self, *args, **kwargs)

    def neighbors(pts, nodes, k):
        try:
            return native_neighbors(pts, nodes, k)
        except RuntimeError as error:
            if "Not compiled with GPU support" not in str(error):
                raise
        decoder4d._knn = torch_neighbors
        return torch_neighbors(pts, nodes, k)

    native_neighbors = decoder4d._knn
    decoder4d._knn = neighbors
    VideoTo4DPipeline.EMBED_CHUNK = 1
    VideoTo4DPipeline.get_condition_input = condition_once
    VideoTo4DPipeline.sample_slat = appearance
    runpy.run_path("inference/infer.py", run_name="__main__")


if __name__ == "__main__":
    main()
