from dataclasses import dataclass, field

from param_graph.elements.base_elements import Artifact, Asset
from param_graph.registry import register

@register('text')
@dataclass(kw_only=True)
class Text(Artifact):
    """A generated text: the completion is stored as a UTF-8 .txt asset, the prompt that produced it in context."""
    file: Asset
    # The opening of the text, so nodes and lists can show it without reading the file
    preview: str = ""
    num_tokens: int = 0
    embeddings: dict = field(default_factory=dict)
    type: str = 'text'
