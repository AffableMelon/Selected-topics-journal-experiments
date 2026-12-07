from src.eda.local_search import FixedGenerationSwapMixin
from src.eda.pbil import PBIL
from src.eda.umda import UMDA


class PBIL_Swap(FixedGenerationSwapMixin, PBIL):
    pass


class UMDA_Swap(FixedGenerationSwapMixin, UMDA):
    pass
