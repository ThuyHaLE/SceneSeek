# tools/search_similar.py

import torch
import torch.nn.functional as F
import model_state

def similarities_calculating(tensor_1, 
                             tensor_2, 
                             dim=2):
    """
    Calculates the cosine similarity between two tensors and normalizes the result.

    Args:
        tensor_1 (torch.Tensor): First tensor.
        tensor_2 (torch.Tensor): Second tensor.
        dim (int): Dimension along which similarity is calculated.

    Returns:
        tuple: Raw cosine similarities and normalized similarity weights.
    """

    # Calculate cosine similarity and normalize the result
    similarities = F.cosine_similarity(tensor_1, 
                                       tensor_2, 
                                       dim=dim)
    min_similarity = torch.min(similarities)
    max_similarity = torch.max(similarities)
    similarity_weights = (similarities - min_similarity) / (max_similarity - min_similarity)

    return similarities, similarity_weights

def search_similar(row_idx: int, top_k: int = 50) -> tuple[list[float], list[int]]:
    # Tận dụng HNSW index để tìm kiếm các vector tương tự với vector tại row_idx 
    # (thay vì sử dụng riêng encoded_frames.pt như bản cũ)
    index = model_state.HNSW_JINACLIPV2.index
    query = index.reconstruct(int(row_idx)).reshape(1, -1)
    distances, indices = index.search(query, top_k)
    pairs = [(1 - float(d) / 2, int(i))      # L2 bình phương -> cosine
             for d, i in zip(distances[0], indices[0]) if i != -1]
    return [s for s, _ in pairs], [i for _, i in pairs]