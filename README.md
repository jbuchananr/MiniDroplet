## MiniDroplet
MiniDroplet is an assistant that runs LFM2.5 as an orchestrator to eventaully get work done for me while I sleep or while I am out

### Serve Model Mac Mini
`export /Volumes/JON_2TB_SSD/huggingface` 
`mlx_lm.server --model LiquidAI/LFM2.5-1.2B-Instruct-MLX-bf16` 

## Current Features
* Create PRs in workspace 
* Web Search
* Embedding memory 

## Future Features
* Calendar sync
* todo list sync
* email sync 
* budget sync
* browser hook up
* Auto process github issues 
    * Codebase indexing (index codebase into chroma db) -> send relevant context + issue to claude code to implement