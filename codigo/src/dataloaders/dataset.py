from torch.utils.data import Dataset
from typing import List, Callable, Optional

from .types import PersonDocument


class DocumentDataset(Dataset):
    """A minimal dataset for PersonDocuments.
    Stores documents in memory and optionally applies a transform.
    """

    def __init__(self, documents: List[PersonDocument], 
                 transform: Optional[Callable] = None):
        self.documents = documents
        self.transform = transform

    def __len__(self):
        return len(self.documents)

    def __getitem__(self, idx: int):
        doc = self.documents[idx]
        if self.transform:
            doc = self.transform(doc)
        return doc