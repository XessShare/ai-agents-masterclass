---
id: LP-08
titel: Lokale Modelle und der lokale KI-Stack
typ: lernmodul
status: geprueft
verifiziert_am: 2026-12-03
review_bis: 2027-03-03
repo_ordner: local-ai-packaged, llama3-function-calling-agent, local-llm-tool-calling
bezug: TR-030, TR-031, TR-032, TR-033, TR-034, TR-021
tags: lokal, ollama, open-weights, datenschutz
quellen:
  - https://kxdevelopers.com/blogs/best-local-llm-tools-2026
  - https://ctaio.dev/en/local-ai/ollama-vs-lm-studio
  - https://docs.vllm.ai/en/latest/features/tool_calling.html
  - https://vdf.ai/blog/best-local-llm-for-agents-tool-calling/
---

# LP-08 – Lokale Modelle und der lokale KI-Stack

**Lernziel:** Agenten mit Open-Weight-Modellen auf eigener Hardware betreiben und wissen, wo die Grenzen liegen.

## Damals
`local-ai-packaged`: Docker Compose mit n8n, Ollama, Open WebUI, **Flowise**, Qdrant, Postgres. Llama 3 für Function Calling.

## Heute (Stand 2026-12-03)
| Schicht | Empfehlung | Lizenz | Hinweis |
|---|---|---|---|
| Modelle laufen lassen (1 Person) | **Ollama** 0.40.x | MIT | API ohne Login, nie ins Netz hängen |
| Engine / exotische Hardware | **llama.cpp** | MIT | Basis der meisten lokalen Tools, GGUF |
| Server für viele Nutzer | **vLLM** | Apache 2.0 | Tool-Calling per `--enable-auto-tool-choice --tool-call-parser …` |
| Chat-Oberfläche fürs Team | **Open WebUI** 0.13.x | **eigene Lizenz** | Branding-Klausel ab 50 Nutzern, nicht OSI |

**Modelle für Tool-Calling** (Herstellerangaben, *selbst testen*): Qwen3.x-Familie, gpt-oss-20b/120b (Apache 2.0), Gemma 4, GLM-4.7-Flash.
Faustregel: unter etwa 7B Parametern werden mehrstufige Tool-Ketten unzuverlässig. Mit 8–32B anfangen.

**Umgesetzt in `local-ai-packaged` (Branch `modernize-2026`, 2026-12-03):** Flowise ist archiviert (LP-06) und wurde aus dem Compose-Stack entfernt. Ollama, Postgres und Qdrant sind nur noch über `127.0.0.1` erreichbar.

## Übung
`llama3-function-calling-agent` auf ein aktuelles Qwen3-Modell in Ollama umstellen und die Trefferquote bei 20 Tool-Aufrufen gegen Claude vergleichen.
