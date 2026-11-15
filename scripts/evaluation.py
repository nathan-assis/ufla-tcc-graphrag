"""
Avaliação do pipeline GraphRAG (etapa de COLETA).

Executar da raiz do projeto:
    python -m scripts.evaluation

Coleta, por pergunta: tempo por etapa, RAM e VRAM (média/pico), tokens,
Recall@k, comparação seeds x subgrafo (Steiner), contexto, resposta e BERTScore.
Faithfulness e Answer Correctness (LLM-juiz) devem ser calculadas depois,
lendo o JSON gerado, para que as chamadas ao juiz não interfiram nas
medições de tempo/memória.

Correções desta versão:
  1. REF_ID_OFFSET: os `vertices_relevantes` do DATASET estavam 3 abaixo dos
     IDs do grafo; o offset é aplicado ao carregar (e validado contra o grafo).
  2. A pergunta é embutida com is_query=True, igual ao retrieval.py.
  3. RAM e VRAM são medidas apenas para este processo Python + a árvore de
     processos do container Ollama (PID obtido via `docker inspect`), e não
     mais para todos os processos "ollama" da máquina compartilhada.

Configuração do processo Ollama (uma das opções):
  - nome do container em OLLAMA_CONTAINER (padrão: ollama-tcc-graphrag), ou
  - variável de ambiente OLLAMA_PID=<pid do `ollama serve` no host>.

Dependência extra para VRAM:  pip install nvidia-ml-py
"""
import json
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import psutil
from bert_score import score as bert_score

try:
    import pynvml
    pynvml.nvmlInit()
    NVML_OK = True
except Exception as e:  # sem driver/biblioteca: VRAM fica como None
    print(f"[aviso] NVML indisponível, VRAM não será medida: {e}")
    NVML_OK = False

from src.generation import generation_with_stats
from src.indexing import index
from src.retrieval import get_tok_k
from src.utils.embedder import build_embeddings, get_embedding_model
from src.utils.graph_builder import build_subgraph

# ----------------------------------------------------------------- config
SEEDS_K = 5                   # mesmo k usado em retrieval.py
K_VALUES = [1, 3, 5, 10]      # valores de k para Recall@k
N_RUNS = 3                    # repetições (desempenho)
WARMUP = True                 # descarta a 1ª execução (carga do modelo no Ollama)
OUTPUT_DIR = Path("assets/output/evaluation")

# Os IDs de referência foram anotados 3 abaixo dos IDs do grafo.
REF_ID_OFFSET = 3

OLLAMA_CONTAINER = os.environ.get("OLLAMA_CONTAINER", "ollama-tcc-graphrag")
SAMPLE_INTERVAL = 0.1         # segundos entre amostras de RAM/VRAM

RUN_BERTSCORE = True
BERT_LANG = "pt"
BERT_MODEL_TYPE = "xlm-roberta-large"
BERT_RESCALE = True           # se der erro de baseline, deixe False


DATASET = [
    {
        "id": "q01",
        "pergunta": "Quanto de microplástico foi ingerido por animais aquáticos? Quais espécies mais consumiram?",
        "resposta_referencia": "Os trabalhos recuperados mostram que animais aquáticos de várias espécies ingerem microplásticos, mas não há um valor único: a quantidade varia por estudo e por espécie. Peixes migradores juvenis do Rio das Velhas (Prochilodus costatus, Salminus franciscanus e Megaleporinus obtusidens): 304 partículas em 30 indivíduos (10 por espécie); todas as espécies ingeriram microplásticos, com predominância de fragmentos e fibras [TCC 3691]. Peixes de um riacho urbano em Lavras: o lambari (Psalidodon paranae) teve as maiores taxas de ingestão, o barrigudinho (Poecilia reticulata) teve consumo intermediário e a tuvira (Gymnotus sylvius) teve os menores índices; predominaram fibras transparentes e azuis [TCC 2288]. Knodus moenkhausii no reservatório de Furnas: microplásticos em cerca de 50% dos estômagos analisados [TCC 2329]. Krill antártico: microplásticos estavam entre os itens alimentares mais frequentes nos estômagos, com contaminação elevada nas Ilhas Órcades do Sul [TCC 2336]. O caranguejo-seta Stenorhynchus seticornis teve microplásticos entre as categorias de itens alimentares encontradas [TCC 2403]. Em camarões Macrobrachium amazonicum da Represa do Funil, o estudo verificou a presença de microplásticos no sedimento e nos estômagos, mas o resumo não traz os resultados [TCC 2198]. Revisões indicam que a ingestão por animais e a biomagnificação já foram comprovadas [TCC 3930]; uma revisão de 45 artigos brasileiros reúne 14 estudos sobre a biota [TCC 5433].\nNo comparativo direto entre espécies, o lambari foi a mais vulnerável [TCC 2288]. Os trabalhos não trazem um ranking geral de espécies nem a quantidade total ingerida por animais aquáticos.",
        "vertices_relevantes": ["3691", "2288", "2198", "2329", "2336", "2403", "3930", "5433", "3784", "3707"]
    },
    {
        "id": "q02",
        "pergunta": "Como remover microplásticos do ambiente ou reduzir sua geração?",
        "resposta_referencia": "Os trabalhos recuperados apontam estratégias de remoção e de redução da geração de microplásticos.\nRemoção: Biorremediação com microalgas é apresentada como alternativa promissora, eficiente, de baixo custo e sustentável para tratar efluentes contaminados com microplásticos; o resumo não traz os resultados experimentais [TCC 3707].\nRedução da geração: Economia circular nas empresas: reduzir o uso e a produção de plásticos, reciclar e reutilizar, redesenhar produtos; as medidas são consideradas promissoras para reduzir o uso de microplásticos [TCC 3784]. Trocar encapsulamentos com polímeros sintéticos, fonte de microplásticos, por bactérias promotoras de crescimento revestidas com micronutrientes à base de cobre em nanofertilizantes [TCC 8207]. Alternativas aos plásticos de uso único: polímeros biodegradáveis e de base biológica (melhores em aquecimento global e uso de energia, mas piores em eutrofização e acidificação na análise de ciclo de vida), mudança de comportamento do consumidor e incentivo ao uso de sacolas reutilizáveis [TCC 3903]; comparação, por análise de ciclo de vida, entre embalagens de EPS, PLA e porcelana para identificar a de menor impacto [TCC 3680]. Tratamento e reciclagem de resíduo plástico: a gaseificação catalítica do PET em água supercrítica gera hidrogênio e metano [TCC 6098]. Revisão: são necessárias políticas e tecnologias que minimizem os resíduos plásticos e permitam seu tratamento eficaz [TCC 3930].\nO contexto não traz técnicas de remoção de microplásticos em outros meios, como solo ou sedimento.",
        "vertices_relevantes": ["3707", "3784", "3930", "8207", "3903", "3680", "6098", "3832", "5433", "3691"]
    },
    {
        "id": "q03",
        "pergunta": "Para que finalidades o blockchain pode ser aplicado na gestão de recursos hídricos e em projetos ambientais?",
        "resposta_referencia": "Os trabalhos recuperados apresentam três finalidades: Gestão do uso de águas outorgadas: sistema automatizado com blockchain e contratos inteligentes (Hyperledger Sawtooth) que integra as regras de negócio, fortalecendo segurança, transparência e imutabilidade e promovendo uma gestão mais eficiente e sustentável dos recursos hídricos [TCC 1938]. Monitoramento do uso de água: sensores IoT registram de forma precisa e frequente a quantidade de água utilizada, e os registros são gravados em uma blockchain permissionada, o que garante a confiabilidade dos dados e sua rastreabilidade [TCC 1939]. Projetos ambientais (crédito de carbono): auditabilidade de projetos de redução de emissões no âmbito do Mecanismo de Desenvolvimento Limpo, com transparência, confiabilidade e integridade das informações [TCC 8500].\nEm resumo, o blockchain é aplicado para controle automatizado de regras de uso da água, monitoramento rastreável do consumo e auditoria de projetos ambientais.",
        "vertices_relevantes": ["1938", "1939", "8500", "4690", "1860", "8468", "8393", "1979", "5113", "2714"]
    },
    {
        "id": "q04",
        "pergunta": "Que lacunas ou indefinições existem na legislação de proteção de dados e de tecnologia no Brasil (LGPD e normas correlatas)?",
        "resposta_referencia": "Os trabalhos recuperados apontam estas lacunas e indefinições: Responsabilidade civil: a LGPD não define claramente o regime aplicável em incidentes de segurança, e os estudiosos divergem [TCC 2715]; o legislador foi omisso [TCC 2798]. Ambos concluem que a responsabilidade subjetiva é a mais adequada. Relações de trabalho: a lei não traz dispositivo específico sobre tratamento de dados entre empregado e empregador, o que gera margem para discricionariedade e interpretações divergentes nos tribunais trabalhistas [TCC 2832]. Telemedicina: a Resolução CFM 2.314/2022 não aborda a responsabilização ético-profissional por vazamento de dados sensíveis, e a falta de clareza dificulta definir as responsabilidades de cada agente [TCC 2711]. Adolescentes: o consentimento previsto no art. 14, §1º da LGPD é insuficiente para proteger os dados pessoais desse público [TCC 2707]. Campanhas eleitorais: a LGPD pode oferecer um aparato seguro, mas não se pode afirmar que supra sozinha os desafios da autodeterminação informacional [TCC 2959]. Inteligência artificial: a legislação sobre racismo algorítmico é incipiente e as normas esparsas enfrentam obstáculos para produzir efeito satisfatório [TCC 2457]; uma modelagem de ameaças identificou lacunas de governança específicas para sistemas baseados em LLM [TCC 1827]. Aplicação da lei: vazamentos no Judiciário decorrem mais da inaplicabilidade dos dispositivos da LGPD do que da ausência de lei [TCC 2804]. Marco Civil da Internet: trouxe mais clareza e segurança jurídica, mas a evolução tecnológica demanda atualizações [TCC 2560].",
        "vertices_relevantes": ["2715", "2798", "2832", "2711", "2707", "1827", "2959", "2804", "2457", "2560"]
    },
    {
        "id": "q05",
        "pergunta": "Em quais tarefas as redes neurais convolucionais (CNNs) podem ser aplicadas?",
        "resposta_referencia": "Os trabalhos recuperados mostram CNNs (e variantes como Faster R-CNN, Mask R-CNN, MobileNetV2 e EfficientNet-lite) aplicadas a estas tarefas: Detecção e rastreamento de objetos: suínos em granjas, para analisar o comportamento alimentar (Faster R-CNN, precisão de 95,8%) [TCC 5185]; falhas como diodos e hotspots em módulos fotovoltaicos, a partir de imagens térmicas de drones (Mask R-CNN e Faster R-CNN) [TCC 5745]. Segmentação, contagem e classificação: Mask R-CNN para contar e classificar o grau de maturação de frutos de café (mAP de 93) [TCC 5070]; segmentação de solo em imagens aéreas de plantações de soja [TCC 5142] (resumo omitido; a informação vem apenas do título). Classificação de imagens: torra de grãos de café em dispositivo embarcado (MobileNetV2, 95% de acurácia operacional) [TCC 1855]; identificação do inseto Diaphorina citri em armadilhas adesivas (MobileNetV2, acurácia média de 89,29%) [TCC 5013]; inspeção de peças em linha de produção (EfficientNet-lite, acurácia superior a 99,6%) [TCC 4967]. Estimativa de profundidade em aplicativo móvel, para mobilidade assistida [TCC 5052]. Reconhecimento facial para segurança de casas inteligentes [TCC 2067]. Processamento de texto: classificação de sentimentos positivos ou negativos em reviews do IMDB [TCC 1918].",
        "vertices_relevantes": ["5185", "5070", "1855", "5013", "5142", "5052", "1918", "2067", "5745", "4967"]
    },
    {
        "id": "q06",
        "pergunta": "Como aplicar grandes modelos de linguagem e IA generativa no contexto educacional?",
        "resposta_referencia": "Os trabalhos recuperados indicam estas formas de aplicação: Educação básica: um mapeamento sistemático investiga o uso da IA generativa no contexto escolar (percepções de professores e alunos, ferramentas mais usadas e barreiras) para propor diretrizes de apoio ao trabalho pedagógico; o estudo aponta a lacuna de formação específica dos professores [TCC 1832]. Ambientes virtuais de aprendizagem: plugins do Moodle com LLMs para apoiar a criação de conteúdos educacionais, a aprendizagem personalizada, recomendações automatizadas e a detecção de plágio [TCC 1852]. Correção e feedback: protótipo de feedback automatizado para exercícios de Programação Orientada a Objetos com LLMs (LangGraph), que reduz o esforço docente e oferece retorno personalizado; os experimentos são iniciais [TCC 1840]. Educação ambiental: vídeos produzidos com ferramentas de IA para divulgar conteúdos sobre avifauna em plataformas digitais [TCC 5388]. Gestão institucional: consulta em linguagem natural a documentos normativos da UFLA com LLMs locais e RAG [TCC 8383].\nCuidados: o uso intensivo e acrítico de chatbots pode comprometer o pensamento crítico e a autonomia intelectual dos estudantes; a mitigação depende de letramento digital, mediação pedagógica e uso reflexivo da IA [TCC 8376].",
        "vertices_relevantes": ["1832", "1852", "1840", "8376", "5388", "8383", "1899", "8409", "6488", "5090"]
    },
    {
        "id": "q07",
        "pergunta": "Como prevenir, diagnosticar e controlar a mastite bovina? Qual antisséptico é mais eficiente in vitro?",
        "resposta_referencia": "Prevenção e controle: Medidas fundamentais: boas práticas de ordenha, limpeza e desinfecção dos equipamentos e antissepsia dos tetos [TCC 8899]. A técnica de dipping tem duas etapas: o pré-dipping reduz a carga microbiana antes da ordenha e o pós-dipping evita a contaminação pelo canal do teto, que fica aberto por cerca de 2 horas após a ordenha [TCC 4612]. Os produtos tradicionais usam iodo, cloro e peróxidos; compostos naturais, como óleo de alecrim-pimenta e extrato de própolis, são estudados como alternativas [TCC 4612]. Fator predisponente: hiperqueratose do esfíncter do teto, associada a traumas da ordenha como sobreordenha, pressão inadequada das teteiras e ajustes de vácuo incorretos [TCC 8607]. Em propriedades atendidas pela Emater, 65% realizam pré e pós-dipping e 70% fazem o teste da caneca telada; 52,94% relatam mastite clínica e subclínica [TCC 8958]. Um projeto de redução da CCS combinou Boas Práticas Agropecuárias e capacitação dos produtores [TCC 7099].\nDiagnóstico: Cultura microbiológica convencional (padrão-ouro) e métodos rápidos de cultura [TCC 8604]; California Mastitis Test (CMT) e cultura microbiológica [TCC 7099]; teste da caneca telada [TCC 8958]; identificação de patógenos e antibiogramas pelas metodologias do NMC e do CLSI [TCC 7341]; contagem de células somáticas (CCS) para monitorar a mastite subclínica [TCC 8599].\nAntisséptico mais eficiente in vitro: A clorexidina: inibiu todas as bactérias estudadas já na menor concentração testada, indicando amplo espectro [TCC 8899]. O triclosano agiu bem contra Staphylococcus coagulase negativa, S. aureus e S. agalactiae, mas não contra E. coli; a amônia quaternária não agiu contra S. uberis; o glutaraldeído não teve ação e não é indicado [TCC 8899].",
        "vertices_relevantes": ["8899", "4612", "8607", "8604", "7099", "7341", "8599", "7517", "8958", "7454"]
    },
    {
        "id": "q08",
        "pergunta": "Quais herbicidas pré-emergentes são seletivos para a canola e como os bioestimulantes entram nesse contexto?",
        "resposta_referencia": "Herbicidas pré-emergentes seletivos para a canola: No híbrido Diamond, não houve fitotoxidez com Diuron (750 g i.a./ha), Diuron + S-metolacloro (750 + 720 g i.a./ha), Clomazone (375 g i.a./ha) e Hexazinona + Diuron (132 + 468 g i.a./ha); a combinação Hexazinona + Diuron teve os maiores valores de massa fresca, massa seca, altura e SPAD. Sulfentrazone (100 e 200 g i.a./ha), Clomazone (500 g i.a./ha) e Hexazinona + Diuron na dose maior não constam entre os seletivos [TCC 1313]. Clomazona (Gamit®) no híbrido Hyola 433: a fitotoxidez aumenta com a dose e é menor em solo arenoso; os melhores resultados ocorreram com a menor dose (45 g i.a.) em solo arenoso [TCC 1294]. A ametrina, uma triazina, é avaliada em híbridos TT e CT por fenotipagem multiespectral, pois exige avaliação criteriosa de seletividade; o resumo não traz os resultados [TCC 923].\nBioestimulantes: Roadster® e Sergomil® L60 foram testados para mitigar a fitointoxicação por quincloraque + dicamba na canola; o resumo não traz os resultados [TCC 1010]. Bioestimulantes à base de Ascophyllum nodosum, associados ao boro, são avaliados na canola para mitigar o estresse térmico, o vingamento floral e a formação de síliquas, sem relação direta com herbicidas [TCC 948]. Em outra cultura (milho), os bioestimulantes Bioufla (Bacillus) e Initiate Soy apresentaram resultados na detoxificação do herbicida 2,4-D em estádio inicial [TCC 1813].",
        "vertices_relevantes": ["1313", "1294", "1010", "923", "948", "1813", "1230", "1185", "1145", "1001"]
    },
    {
        "id": "q09",
        "pergunta": "De que formas IA e aprendizado de máquina podem ser aplicados à cadeia produtiva do café?",
        "resposta_referencia": "Os trabalhos recuperados mostram IA e aprendizado de máquina em várias etapas da cadeia do café: Monitoramento da lavoura: YOLOv8, K-means e SAM para quantificar frutos e estágios de maturação, detectar doenças foliares e analisar a florada, com um LLM como assistente virtual para decisões de manejo [TCC 2186]; Random Forest com variáveis obtidas por RPA para estimar o enfolhamento do cafeeiro (R² de 0,76 e RMSE de 13) [TCC 911]; contagem de mudas e detecção de falhas de plantio em imagens de RPA com YOLOv3, com cerca de 95% de acerto [TCC 4946], e com rede neural convolucional YOLO [TCC 3660]. Maturação dos frutos: Mask R-CNN para contar e classificar frutos por grau de maturação (mAP de 93) [TCC 5070]; algoritmo KNN em aplicativo Matlab para classificar graus de maturação [TCC 5101]. Colheita: redes neurais artificiais preveem a eficiência de derriça, a eficiência de colheita e a perda de chão da colhedora (R² de 0,94, 0,97 e 0,93), com LIME para interpretar os fatores mais influentes [TCC 3614]. Qualidade e torra: CNN MobileNetV2 no NVIDIA Jetson Nano para classificar a torra, com 95% de acurácia operacional e 12 FPS; a acurácia caiu de 100% para 66% na validação in situ antes da fusão de dados [TCC 1855]. Mercado: Redes Neurais Líquidas para prever o preço de contratos futuros de café arábica com variáveis climáticas; os modelos GARCH tiveram desempenho equivalente ao passeio aleatório [TCC 5355]. Arquitetura: revisão bibliográfica sobre arquiteturas MLOps para implantar IA na Agricultura 5.0 e na cafeicultura [TCC 4999].",
        "vertices_relevantes": ["2186", "3614", "5070", "1855", "911", "4946", "5355", "4999", "5101", "3660"]
    },
    {
        "id": "q10",
        "pergunta": "Como aplicar aprendizado de máquina e deep learning ao diagnóstico e ao apoio à decisão clínica?",
        "resposta_referencia": "Os trabalhos recuperados mostram estas formas de aplicação: Prognóstico em UTI: modelos de aprendizado de máquina explicáveis (SVM, Random Forest, Regressão Logística, KNN, Árvore de Decisão e Gradient Boosting) com SHAP para prever a morte por sepse; SVM e Regressão Logística foram os melhores (80% de acurácia e de f1) e a explicabilidade permite decisões conscientes pela equipe médica [TCC 1980]. Saúde mental: detecção do Transtorno Depressivo Maior por sinais de EEG com SVM, Random Forest, XGBoost e EEGNet (CNN); o EEGNet teve o melhor desempenho (86,58% de acurácia, 94,85% de sensibilidade e 80,05% de especificidade), e a validação por sujeito, mais rigorosa que a por época, evita superestimar os resultados [TCC 8360]. Imagens médicas: triagem de tuberculose em radiografias de tórax com curvas principais e redes siamesas, sem CNN, com mais de 80% em todas as métricas [TCC 5082]; ou com uma CNN pré-treinada, via transfer learning, para extrair características [TCC 1997]. Dados médicos em fluxo: aprendizado incremental online (ECM e FBeM) para classificar dados de câncer de mama, doença cardíaca e Parkinson [TCC 5211]. Classificação de risco: redes neurais artificiais em software de apoio a profissionais de saúde para classificar o risco de pé diabético [TCC 5199]. Medicina veterinária: U-Net para segmentar o corpo lúteo em ultrassonografia e apoiar o diagnóstico precoce de gestação em bovinos (Dice médio acima de 0,90; acurácia de 88% do diagnóstico por Doppler) [TCC 8606]. IA na suinocultura é apontada para a detecção precoce de doenças e o monitoramento sanitário [TCC 8573].",
        "vertices_relevantes": ["1980", "8360", "5082", "1997", "5211", "5199", "8606", "5168", "8573", "8499"]
    },
]

def shift_ids(ids: list[str], offset: int = REF_ID_OFFSET) -> list[str]:
    """Converte IDs de referência (anotados) para IDs do grafo."""
    return [str(int(i) + offset) for i in ids]


# ------------------------------------------------------------- utilitários
@contextmanager
def timer(store: dict, key: str):
    t0 = time.perf_counter()
    yield
    store[key] = time.perf_counter() - t0


def resolve_ollama_pid() -> int:
    """
    PID (no host) do processo principal do Ollama que atende esta avaliação.
    Falha de forma explícita em vez de cair em "todo processo chamado ollama",
    que numa máquina compartilhada contaria o Ollama de outros usuários.
    """
    env = os.environ.get("OLLAMA_PID")
    if env:
        return int(env)
    try:
        out = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Pid}}", OLLAMA_CONTAINER],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
        pid = int(out)
    except Exception as e:
        raise RuntimeError(
            f"Não foi possível obter o PID do container '{OLLAMA_CONTAINER}' "
            f"({e}). Defina OLLAMA_PID=<pid do 'ollama serve'> ou ajuste "
            f"OLLAMA_CONTAINER."
        ) from e
    if pid <= 0:
        raise RuntimeError(f"Container '{OLLAMA_CONTAINER}' não está em execução.")
    return pid


OLLAMA_PID = resolve_ollama_pid()
SELF_PID = os.getpid()


def _ollama_pids() -> set[int]:
    """PID do serve + runners filhos (recalculado a cada amostra: os runners
    sobem e descem conforme o modelo é carregado/descarregado)."""
    try:
        root = psutil.Process(OLLAMA_PID)
        return {root.pid, *(c.pid for c in root.children(recursive=True))}
    except psutil.NoSuchProcess:
        return set()


def _rss_mib(pids: set[int]) -> float:
    total = 0
    for pid in pids:
        try:
            total += psutil.Process(pid).memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total / 2**20


def _vram_by_pid() -> dict[int, float]:
    """VRAM (MiB) por PID, somando todas as GPUs. PIDs são os do host."""
    out: dict[int, float] = {}
    if not NVML_OK:
        return out
    for i in range(pynvml.nvmlDeviceGetCount()):
        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
        try:
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        except pynvml.NVMLError:
            continue
        for p in procs:
            used = p.usedGpuMemory
            if used is None or used > 2**60:  # NVML_VALUE_NOT_AVAILABLE
                continue
            out[p.pid] = out.get(p.pid, 0.0) + used / 2**20
    return out


def snapshot() -> dict:
    mine, oll = {SELF_PID}, _ollama_pids()
    vram = _vram_by_pid()
    snap = {
        "ram_python": _rss_mib(mine),
        "ram_ollama": _rss_mib(oll),
    }
    if NVML_OK:
        snap["vram_python"] = sum(v for p, v in vram.items() if p in mine)
        snap["vram_ollama"] = sum(v for p, v in vram.items() if p in oll)
    return snap


class ResourceSampler(threading.Thread):
    """Amostra RAM (RSS) e VRAM deste processo + árvore do Ollama (MiB)."""

    def __init__(self, interval: float = SAMPLE_INTERVAL):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: list[dict] = []
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            self.samples.append(snapshot())
            time.sleep(self.interval)

    def stop(self) -> dict:
        self._halt.set()
        self.join()
        s = self.samples or [snapshot()]

        ram = [x["ram_python"] + x["ram_ollama"] for x in s]
        res = {
            "ram_media_mib": float(np.mean(ram)),
            "ram_pico_mib": float(max(ram)),
            "ram_ollama_pico_mib": float(max(x["ram_ollama"] for x in s)),
        }
        if NVML_OK:
            vram = [x["vram_python"] + x["vram_ollama"] for x in s]
            res.update({
                "vram_media_mib": float(np.mean(vram)),
                "vram_pico_mib": float(max(vram)),
                "vram_ollama_pico_mib": float(max(x["vram_ollama"] for x in s)),
                "vram_python_pico_mib": float(max(x["vram_python"] for x in s)),
            })
        else:
            res.update({"vram_media_mib": None, "vram_pico_mib": None,
                        "vram_ollama_pico_mib": None, "vram_python_pico_mib": None})
        return res


def recall_at_k(retrieved, relevant, k) -> float:
    rel = set(map(str, relevant))
    return len(set(map(str, retrieved[:k])) & rel) / len(rel)


# ---------------------------------------------------------------- pipeline
def run_once(item, rel_ids, graph, embeddings, model) -> dict:
    times: dict[str, float] = {}
    sampler = ResourceSampler()
    sampler.start()
    t_total = time.perf_counter()
    try:
        with timer(times, "embedding"):
            # is_query=True: igual ao retrieval.py (prompt de query do Qwen3-Embedding)
            msg_emb = build_embeddings(model, item["pergunta"], True)
        with timer(times, "busca_semantica"):
            seeds = get_tok_k(msg_emb, embeddings, SEEDS_K)
        with timer(times, "subgrafo"):
            subgraph = build_subgraph(graph, seeds)
        gen = generation_with_stats(item["pergunta"], subgraph)
        times["contexto"] = gen["t_contexto"]
        times["llm"] = gen["t_llm"]
    finally:
        times["total"] = time.perf_counter() - t_total
        mem = sampler.stop()

    # abaixo: fora da janela de medição de tempo/memória
    return {
        "tempo_s": times,
        "mem": mem,
        "tokens_entrada": gen["prompt_eval_count"],
        "tokens_saida": gen["eval_count"],
        "seeds": [str(s) for s in seeds],
        "seeds_similaridade": [float(embeddings[s] @ msg_emb) for s in seeds],
        "nos_subgrafo": [str(n) for n in subgraph.nodes],
        "n_arestas_subgrafo": subgraph.number_of_edges(),
        "contexto": gen["context"],
        "resposta": gen["response"],
    }


def mean_nested(dicts: list[dict]) -> dict:
    out = {}
    for k in dicts[0]:
        vals = [d[k] for d in dicts if d[k] is not None]
        out[k] = float(np.mean(vals)) if vals else None
    return out


def comparar_seeds_subgrafo(seeds, nos_subgrafo, relevantes) -> dict:
    """Compara os top-k (get_tok_k) com os nós da Steiner tree (build_subgraph)."""
    seeds = [str(s) for s in seeds]
    nos = [str(n) for n in nos_subgrafo]
    rel = set(map(str, relevantes))
    s_set, n_set = set(seeds), set(nos)
    extras = [n for n in nos if n not in s_set]
    return {
        "nos_extras_steiner": extras,
        "seeds_ausentes_no_subgrafo": [s for s in seeds if s not in n_set],
        "relevantes_nos_seeds": sorted(rel & s_set),
        "relevantes_no_subgrafo": sorted(rel & n_set),
        "relevantes_ganhos_steiner": sorted((rel & n_set) - s_set),
        "relevantes_perdidos_steiner": sorted((rel & s_set) - n_set),
        "recall_seeds": len(rel & s_set) / len(rel),
        "recall_subgrafo": len(rel & n_set) / len(rel),
        "precisao_seeds": len(rel & s_set) / max(len(s_set), 1),
        "precisao_subgrafo": len(rel & n_set) / max(len(n_set), 1),
        "n_seeds": len(seeds),
        "n_nos_subgrafo": len(nos),
        "n_nos_extras": len(extras),
        "n_relevantes_entre_extras": len(rel & set(extras)),
    }


def compute_bertscore(results: list[dict]) -> None:
    """Calcula BERTScore (P/R/F1) resposta x referência, em lote, ao final."""
    cands = [r["resposta"] for r in results]
    refs = [r["resposta_referencia"] for r in results]
    P, R, F1 = bert_score(
        cands, refs,
        lang=BERT_LANG,
        model_type=BERT_MODEL_TYPE,
        rescale_with_baseline=BERT_RESCALE,
        verbose=False,
    )
    for r, p, rc, f in zip(results, P, R, F1):
        r["bertscore"] = {"precision": float(p), "recall": float(rc), "f1": float(f)}


def summarize(results: list[dict]) -> dict:
    def m(fn):
        return float(np.mean([fn(r) for r in results]))

    cmp = lambda key: m(lambda r: r["comparacao_seeds_subgrafo"][key])
    resumo = {
        "recall_at_k": {k: m(lambda r: r["recall_at_k"][k]) for k in K_VALUES},
        "seeds_vs_subgrafo": {
            key: cmp(key) for key in [
                "recall_seeds", "recall_subgrafo", "precisao_seeds",
                "precisao_subgrafo", "n_nos_subgrafo", "n_nos_extras",
                "n_relevantes_entre_extras",
            ]
        },
        "tempo_s": mean_nested([r["tempo_s"] for r in results]),
        "memoria_mib": mean_nested([r["mem"] for r in results]),
        "ram_pico_max_mib": max(r["ram_pico_max_mib"] for r in results),
        "tokens_entrada": m(lambda r: r["tokens_entrada"]),
        "tokens_saida": m(lambda r: r["tokens_saida"]),
    }
    vram_picos = [r["vram_pico_max_mib"] for r in results if r["vram_pico_max_mib"] is not None]
    resumo["vram_pico_max_mib"] = max(vram_picos) if vram_picos else None
    if all("bertscore" in r for r in results):
        resumo["bertscore"] = mean_nested([r["bertscore"] for r in results])
    return resumo


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Ollama PID (host): {OLLAMA_PID} | Python PID: {SELF_PID}")

    model = get_embedding_model()
    graph, embeddings = index(model)

    # valida o offset: todo ID de referência deve existir no grafo
    for item in DATASET:
        missing = [v for v in shift_ids(item["vertices_relevantes"]) if v not in graph]
        if missing:
            print(f"[aviso] {item['id']}: IDs inexistentes no grafo após offset: {missing}")

    baseline = snapshot()

    if WARMUP:
        print("warm-up...")
        run_once(DATASET[0], shift_ids(DATASET[0]["vertices_relevantes"]),
                 graph, embeddings, model)

    results = []
    for item in DATASET:
        print(f"[{item['id']}] {item['pergunta'][:60]}")
        rel = shift_ids(item["vertices_relevantes"])
        runs = [run_once(item, rel, graph, embeddings, model) for _ in range(N_RUNS)]

        # ranking completo (fora das medições) para Recall@k
        ranking = get_tok_k(
            build_embeddings(model, item["pergunta"], True), embeddings, max(K_VALUES)
        )
        first = runs[0]

        results.append({
            "id": item["id"],
            "pergunta": item["pergunta"],
            "resposta_referencia": item["resposta_referencia"],
            "vertices_relevantes_originais": item["vertices_relevantes"],
            "vertices_relevantes": rel,   # já com offset, IDs do grafo
            "resposta": first["resposta"],
            "contexto": first["contexto"],
            "ranking_top_k": [str(r) for r in ranking],
            "recall_at_k": {k: recall_at_k(ranking, rel, k) for k in K_VALUES},
            "comparacao_seeds_subgrafo": {
                "seeds": first["seeds"],
                "seeds_similaridade": first["seeds_similaridade"],
                "nos_subgrafo": first["nos_subgrafo"],
                "n_arestas_subgrafo": first["n_arestas_subgrafo"],
                **comparar_seeds_subgrafo(first["seeds"], first["nos_subgrafo"], rel),
            },
            "tokens_entrada": first["tokens_entrada"],
            "tokens_saida": first["tokens_saida"],
            "tempo_s": mean_nested([r["tempo_s"] for r in runs]),
            "mem": mean_nested([r["mem"] for r in runs]),
            "ram_pico_max_mib": max(r["mem"]["ram_pico_mib"] for r in runs),
            "vram_pico_max_mib": (
                max(r["mem"]["vram_pico_mib"] for r in runs) if NVML_OK else None
            ),
        })

    # BERTScore roda só no fim, para o modelo BERT não entrar nas medições
    if RUN_BERTSCORE:
        print("calculando BERTScore...")
        compute_bertscore(results)

    out = {
        "config": {
            "ref_id_offset": REF_ID_OFFSET,
            "is_query": True,
            "seeds_k": SEEDS_K,
            "n_runs": N_RUNS,
            "ollama_pid": OLLAMA_PID,
            "ollama_container": OLLAMA_CONTAINER,
            "vram_medida": NVML_OK,
        },
        "baseline_mib": baseline,
        "resumo": summarize(results),
        "resultados": results,
    }
    path = OUTPUT_DIR / "raw_results.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"salvo em {path}")


if __name__ == "__main__":
    main()