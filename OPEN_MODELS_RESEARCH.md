# Análise dos quatro projetos

Consulta realizada em 15/12/2026 usando as páginas públicas, os READMEs e arquivos de inferência dos repositórios oficiais. O código aberto foi analisado como código-fonte; isso é diferente de descobrir o código privado dos serviços comerciais.

## Comparação prática

| Projeto | O que faz | Forma | Textura/material | Exigência publicada | Encaixe no computador atual |
| --- | --- | --- | --- | --- | --- |
| TRELLIS.2 | Imagem para 3D com representação O-Voxel | Uma imagem, topologia aberta e complexa | Base color, roughness, metallic e opacity nativos | Linux e GPU NVIDIA com pelo menos 24 GB | Não é adequado para a RTX 3060 Ti de 8 GB |
| Hunyuan3D-2.1 | Pipeline separado de forma e pintura PBR | Shape 2.1 | Hunyuan3D-Paint 2.1, com textura PBR | 10 GB forma, 21 GB textura, 29 GB forma + textura | A pintura não cabe; o aplicativo continua usando Hunyuan3D-2mv para vistas |
| Stable Fast 3D | Reconstrução rápida de uma imagem | Feed-forward, derivado do TripoSR | UV, textura, separação de iluminação e parâmetros de material | Cerca de 6 GB para uma imagem | Melhor candidato para substituir o TripoSR no modo de uma imagem |
| InstantMesh | LRM com reconstrução a partir de vistas esparsas | Gera vistas auxiliares com Zero123++ e reconstrói a malha | Vertex color por padrão; textura UV opcional com `--export_texmap` | CUDA 12.1, PyTorch 2.1 e instalação pesada | Alternativa experimental; exige adaptação e validação de memória |

## O que cada código revela

### TRELLIS.2

O repositório da Microsoft descreve o O-Voxel como uma representação em voxel esparso com suporte nativo a superfícies abertas, geometria não-manifold e atributos PBR. A página `trellis2.com` é uma demonstração comercial; a fonte primária para o código é o repositório da Microsoft. O README informa 4 bilhões de parâmetros, resolução de até 1536³ e mínimo de 24 GB de VRAM. O roadmap ainda separa a liberação de inferência e checkpoints, portanto não é correto tratar a página comercial como prova de que o modelo roda localmente neste computador.

### Hunyuan3D-2.1

É o caminho mais interessante para a textura porque o código está aberto. O `hy3dpaint/textureGenPipeline.py` mostra o fluxo: reabrir UV, renderizar mapas de normal e posição em várias câmeras, selecionar vistas, gerar `albedo` e `mr`, aplicar super-resolution, fazer bake, preencher áreas sem cobertura e exportar o GLB. Isso explica por que ele é superior a uma simples projeção RGB. A própria documentação recomenda 21 GB para textura em 512 e 29 GB para forma mais textura. A GPU local não atende essa etapa.

### Stable Fast 3D

É o melhor encaixe técnico para o modo de uma imagem. O `run.py` já recebe resolução da textura, remeshing triangular ou quad e contagem aproximada de vértices. O README diz que o modelo produz UV e textura, faz delight da cor e prevê parâmetros de material, usando cerca de 6 GB de VRAM. Há suporte experimental para Windows e o modelo é gated no Hugging Face. A integração deve ser um backend opcional separado, sem substituir o TripoSR até que o acesso ao checkpoint e a compilação do baker CUDA sejam confirmados.

### InstantMesh

O pipeline é conceitualmente diferente: o Zero123++ cria imagens de vistas esparsas e um modelo LRM reconstrói a malha. O README informa quatro variantes e diz que a exportação padrão é OBJ com vertex colors; `--export_texmap` ativa UV unwrap e textura, com custo adicional. É útil como uma segunda opinião para uma imagem difícil, mas não é a escolha principal para o turnaround já disponível no aplicativo, porque o Hunyuan multivista recebe as vistas reais do usuário.

## Mudanças recomendadas no aplicativo

1. Adicionar Stable Fast 3D como opção de backend para imagem única, com texture resolution, remesh triangular/quad e target vertex count. É a melhoria com maior benefício imediato e menor exigência de VRAM.
2. Manter Hunyuan3D-2mv no modo turnaround. Não trocar automaticamente para Hunyuan3D-2.1 Paint: os requisitos publicados excedem a GPU local.
3. Reaproveitar do Hunyuan Paint a ideia de mapas de normal e posição renderizados e a seleção ponderada de câmeras. O texturizador atual já tem UV e várias vistas, mas ainda projeta RGB; uma futura melhoria pode usar mapas de normal/posição para reduzir mistura entre vistas.
4. Não instalar TRELLIS.2 neste computador. A barreira é VRAM e o próprio README informa que o código é testado somente em Linux.
5. Deixar InstantMesh como backend experimental opcional, depois de medir memória e tempo com uma imagem real.

## Conclusão

Para o objetivo do aplicativo, a ordem técnica é: Stable Fast 3D para melhorar imagem única; Hunyuan3D-2mv para turnaround; Hunyuan3D-Paint somente em uma máquina com mais VRAM; TRELLIS.2 e InstantMesh como experimentos separados. Nenhum desses projetos permite copiar o código privado do Tripo, Meshy, Neural4D ou Hyper3D. Os repositórios abertos permitem reutilizar código segundo suas licenças, mas os pesos e licenças devem ser conferidos antes de distribuição comercial.
