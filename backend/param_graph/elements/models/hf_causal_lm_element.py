from dataclasses import dataclass
from param_graph.registry import register
from .base_model_element import Model
from param_graph.elements.base_elements import Asset

@register('model:hf_causal_lm')
@dataclass(kw_only=True)
class HFCausalLMModel(Model):
    # A directory asset: the Hugging Face model folder (config.json, safetensors weights and tokenizer files),
    # identified by the hash of its contents
    checkpoint: Asset
    # The folder's config.json, kept on the element so the architecture is readable without loading the model
    config: dict
    adapter: str = 'hf_causal_lm'
    output_type: str = 'text'
