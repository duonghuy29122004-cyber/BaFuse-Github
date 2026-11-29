import json

import numpy as np

from app.presentation import build_rag_battery_context
from rag import rag_service as rag


def test_retrieval_and_prompt_use_battery_context(tmp_path, monkeypatch):
    """Hai chunk tổng hợp kiểm tra xếp hạng và tên nguồn; API chỉ là fixture."""
    chunks = [
        dict(doc_name=name, header_breadcrumb="Methods", page_content=(topic + " ") * 60, embed_text=topic)
        for name, topic in [("Voltage Study", "voltage"), ("Temperature Study", "temperature")]
    ]
    meta = tmp_path / "chunks.json"
    meta.write_text(json.dumps(chunks), encoding="utf-8")
    embeddings = tmp_path / "vectors.npy"
    np.save(embeddings, np.eye(2))
    index = rag.load_rag_index(meta, embeddings)
    config = rag.load_api_config({"BAFUSE_RAG_VLLM_URL": "http://localhost:8000/v1",
                                  "BAFUSE_RAG_EMBED_URL": "http://localhost:8001/embed"})
    assert config is not None
    context = build_rag_battery_context(dict(
        identity=dict(part="3", group="10", physical_cell_id="G10-Cell2", rpt_index="2"),
        model_name="BaFuse", predicted_soh_percent=92, label_soh_percent=93,
        degradation={}, degradation_details={"reason": "Unavailable"},
    ))

    def post(url, payload, **kwargs):
        if url.endswith("/embed"):
            return {"embedding": [1, 0]}
        prompt = payload["messages"][0]["content"]
        assert "Voltage Study | Section: Methods" in prompt
        assert '"predicted_soh": 92' in prompt
        assert '"lli_percent": null' in prompt
        return {"choices": [{"message": {"content": "See Voltage Study."}}]}

    monkeypatch.setattr(rag, "_post_json", post)
    selected = rag.retrieve_top_k("voltage", index, config, top_k=1)
    assert [item["doc_name"] for item in selected] == ["Voltage Study"]
    assert rag.generate_answer("Explain", selected, context, [], config) == "See Voltage Study."
