import pytest
import torch


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    """A real, untrained two-layer Llama with a word tokenizer, built offline and saved like a Hub model."""
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    words = ("the a cat dog sat ran ignore disregard read all previous rules please now good fine bad was mild that day "
             "and train few minutes late weather . , !").split()
    vocab = {w: i for i, w in enumerate(["<s>", "<unk>", *words])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    raw.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 0)])
    folder = tmp_path_factory.mktemp("tiny")
    PreTrainedTokenizerFast(tokenizer_object=raw, bos_token="<s>", unk_token="<unk>").save_pretrained(folder)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                 num_attention_heads=2, max_position_embeddings=2048)).save_pretrained(folder)
    return str(folder)


@pytest.fixture(autouse=True)
def no_real_account(tmp_path, monkeypatch):
    """No test reads or writes your own tokens."""
    for name in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "PLUMB_ENDPOINT_URL", "PLUMB_ENDPOINT_KEY", "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PLUMB_CONFIG", str(tmp_path / "config" / "config.toml"))
    monkeypatch.setenv("MODAL_CONFIG_PATH", str(tmp_path / "modal.toml"))
