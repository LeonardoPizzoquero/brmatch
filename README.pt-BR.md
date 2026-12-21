# brmatch

[![PyPI](https://img.shields.io/pypi/v/brmatch)](https://pypi.org/project/brmatch/)

**Encontre a mesma pessoa em cadastros brasileiros bagunçados, e entenda por quê.**

[English](README.md)

Toda empresa brasileira tem o mesmo cliente três vezes: "Maria Aparecida da
Silva" com CPF formatado, "MARIA A. SILVA" sem CPF e "SILVA, Maria" com a data
em outro formato e o celular sem o nono dígito. Ferramentas genéricas de
deduplicação não conhecem o dígito verificador do CPF, as partículas dos nomes
("da", "dos"), "R." e "Rua", nem que "Thiago" e "Tiago" são o mesmo nome.

O brmatch conhece, e não tem dependências:

- **Documentos**: validação e formatação de CPF e CNPJ, incluindo o **CNPJ
  alfanumérico** que começou a valer em 2026 (`12.ABC.345/01DE-35`).
- **Normalização**: telefone no padrão E.164 (com ou sem `+55`, DDD entre
  parênteses, celular antigo de 8 dígitos), CEP, datas (`31/12/1990`, ISO),
  e-mail, tipos de logradouro e abreviações.
- **Nomes**: partículas, sufixos (Filho, Júnior), formato "SOBRENOME, Nome",
  iniciais ("Maria A.") e uma **chave fonética para português**
  (Luiz/Luís, Thiago/Tiago, Sousa/Souza), que mantém Maria e Mario separados.
- **Deduplicação**: com **explicação** de cada ligação, campo a campo.
- **Dados sintéticos**: pessoas fictícias com duplicatas conhecidas, para
  testar um processo sem usar dados pessoais reais (LGPD).

## Resultado com dados reais: candidatos do TSE

O teste de verdade: candidatos das eleições municipais de 2020 e 2024, do
portal de dados abertos do TSE. Muitas pessoas concorrem nas duas, e o desafio
é ligar os registros usando **só o nome e a data de nascimento**. Em 2024 o
CPF não é mais publicado e o e-mail aparece como "não divulgável". O título de
eleitor serve de gabarito e nunca é mostrado ao brmatch.

As regras foram desenvolvidas com 3 estados (SE, AL, PB), e os outros **23
estados** foram rodados **uma única vez**, no fim, como teste:

| método | precisão | revocação | F1 |
|---|---|---|---|
| nome exato | 0,671 | 0,928 | 0,779 |
| nome + data exatos | 1,000 | 0,916 | 0,956 |
| brmatch 0.1 | 0,998 | 0,950 | 0,973 |
| brmatch 0.2 | 0,998 | 0,951 | 0,974 |
| brmatch 0.3 | 0,996 | 0,955 | 0,975 |
| brmatch 0.4 | 0,996 | 0,956 | 0,975 |
| **brmatch 0.5** | 0,995 | 0,956 | **0,975** |

São 973 mil candidaturas e 180 mil pares verdadeiros. O brmatch recupera 42%
dos pares que a comparação exata perde, com quase a mesma precisão. A versão
0.2 traz uma regra para troca de sobrenome, encontrada com o evolab e aprovada
num teste separado (outros estados, eleições de 2012 e 2016). Numa terceira rodada,
o evolab rodou sozinho por 60 gerações e achou regras que levam o F1 do teste
separado (eleições de 2008 e 2012) de 0,987 para 0,992. Elas ainda não estão na
biblioteca, porque parte delas depende do formato dos dados do TSE. Uma quarta rodada, focada
em precisão, venceu de novo num teste separado novo (2004 e 2008). Na versão 0.3, essas regras
foram reescritas para contar pessoas em vez de registros, para valer também num cadastro em que
alguém aparece várias vezes. Elas foram aprovadas num teste separado inédito, as eleições gerais
de 2018 e 2022, e cada ligação agora diz qual regra a fez e por quê. Na tabela de 2020 × 2024 o
F1 vai de 0,9739 para 0,9751. A versão 0.4 traz as regras da sexta rodada para datas com um erro
de digitação e nomes próximos, reescritas da mesma forma e aprovadas em pares de eleições nunca
usados antes (municipais de 2000 e 2004 em SP, AP e RR, gerais de 2002 e 2006): o F1 do teste
separado foi de 0,98266 para 0,98300. Na tabela de 2020 × 2024 o ganho é quase nulo (46 pares a
mais, 31 ligações erradas a mais). A versão 0.5 troca essas regras por um modelo só, encontrado com o
Claude Opus 5.6: quantas outras pessoas teriam os mesmos dados por coincidência? Em cinco estados
nunca usados antes, o F1 foi de 0,97489 para 0,97620. Na tabela de 2020 × 2024 o efeito é pequeno (87
pares a mais, 41 ligações erradas a mais).
Reproduza com `python benchmarks/tse.py --download`. Os dados são públicos,
mas pessoais, por isso ficam só na sua máquina.

Nos dados sintéticos (com CPF, telefone e endereço), o F1 é de 0,997 no perfil
padrão e 0,981 no deslocado. Como o gerador e o deduplicador foram escritos
juntos, a tabela acima, com dados reais, é a que vale.

## Instalação e uso

```bash
pip install "brmatch[mcp]"   # ou só: pip install brmatch

brmatch validate cpf 529.982.247-25
brmatch dedupe clientes.csv --output clientes_deduplicados.csv
```

O `dedupe` aceita CSV com `,` ou `;` e reconhece cabeçalhos comuns em
português (`nome`, `cpf`, `data_nascimento`, `telefone`, `logradouro`,
`bairro`, `cep`...). Para outros nomes de coluna, use `--map name=cliente`. A
coluna `cluster_id` indica quais registros são a mesma pessoa.

Com agentes de IA: `claude mcp add brmatch -- brmatch mcp`. Depois é só pedir
*"veja se esses dois cadastros são a mesma pessoa e me explique"*.

## Contribuindo

Veja o [AGENTS.md](AGENTS.md) (em inglês). Padrões reais de erro em cadastros
(anonimizados) são a contribuição mais valiosa.

## Licença

MIT
