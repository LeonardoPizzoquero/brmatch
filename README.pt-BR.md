# brmatch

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

## Resultado

| método | perfil | F1 |
|---|---|---|
| só nome igual | padrão / deslocado | 0,612 / 0,457 |
| só CPF igual | padrão / deslocado | 0,778 / 0,553 |
| **brmatch** | padrão / deslocado | **0,997 / 0,979** |

**Atenção a esses números.** Os dados são sintéticos, e o gerador e o
deduplicador foram escritos pelas mesmas pessoas. O teste mostra que o
brmatch trata os tipos de erro que ele modela, e o quanto ele supera o
habitual "juntar por CPF". Não é uma medição em dados reais de clientes. O
perfil deslocado tem apelidos ("Zé") e sobrenome de casamento, que o brmatch
ainda não trata: é aí que está a revocação que falta.

## Instalação e uso

```bash
pip install "brmatch[mcp] @ git+https://github.com/LeonardoPizzoquero/brmatch"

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
