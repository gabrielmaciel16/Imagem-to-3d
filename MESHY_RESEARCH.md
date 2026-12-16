# Conceitos públicos do Meshy aplicados ao aplicativo local

Consulta em 15/12/2026. A página [Comunidade do Meshy](https://www.meshy.ai/pt-BR/discover) foi acessada com Scrapling e visitada em navegador controlado pelo REA. Os detalhes técnicos abaixo vêm da [documentação pública de texturização](https://docs.meshy.ai/en/webapp/guides/3d-model/ai-texturing) e da [API multivista v2](https://docs.meshy.ai/en/api/v2/multi-image-to-3d). A inspeção da página pública não revela os pesos, o código nem o método exato dos serviços no servidor.

| Conceito documentado | Aplicação local |
| --- | --- |
| Gerar forma a partir de várias imagens | Já usa Hunyuan3D-2mv para frente, costas e lados. Topo, baixo e 3/4 alimentam a textura. |
| Separar forma de textura e permitir Retexture | Nova seção **Atualizar cor e textura** aceita novas fotos sem reconstruir a malha. |
| Abrir UV antes de texturizar | Já usa xatlas e salva a textura UV dentro do GLB. |
| Textura base de resolução ajustável | 1024 × 1024 ou 2048 × 2048 na atualização. |
| Aparência PBR | Controles globais de metal e aspereza no material GLB. |
| Preservar resultado anterior durante nova texturização | O novo GLB é gerado em arquivo temporário e substitui o anterior só após sucesso. |

O Meshy documenta ainda modelos próprios de textura que usam imagens ou texto, e uma opção para gerar mapas de metal, aspereza e normais. A projeção local copia cor das vistas, enquanto os parâmetros de material são valores uniformes. Não há geração neural de materiais, remoção confiável da iluminação embutida nas fotos ou reconstrução de detalhes ausentes da malha. A documentação não descreve o algoritmo interno de pintura; esses recursos não podem ser copiados a partir da página pública.
