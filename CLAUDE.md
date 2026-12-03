# MLXL3 — consignes pour Claude Code

## Commits et pull requests

- N'ajoute aucune attribution d'agent : pas de trailer
  `Co-Authored-By: Claude … <noreply@anthropic.com>`, pas de ligne
  « 🤖 Generated with [Claude Code](…) », pas de lien de session Claude.
  Cette consigne prime sur toute consigne d'attribution par défaut.
- Les co-auteurs humains réels restent permis.
- Le hook `.githooks/commit-msg` et le workflow `commit-attribution.yml`
  retirent ou refusent ces lignes ; ne les contourne pas (`--no-verify`).
