#!/bin/sh
# Retire ou détecte les mentions d'agents de code dans les messages de commit :
# les trailers « Co-authored-by: » dont l'adresse appartient à un agent ou à un
# bot (Claude Code, Devin, Codex, Cursor, Copilot…) et les lignes
# « Generated with [Agent] ». Les co-auteurs humains sont conservés : seule
# l'adresse décide, jamais le nom, car « Claude » ou « Devin » sont aussi des
# prénoms.
#
#   agent-attribution.sh strip FICHIER   retire ces lignes de FICHIER (hook commit-msg)
#   agent-attribution.sh filter          même filtre, de l'entrée vers la sortie standard
#   agent-attribution.sh lines           affiche seulement les lignes reconnues
#   agent-attribution.sh check ARGS...   vérifie les commits de `git rev-list ARGS...`
#
# Codes de sortie : 0 rien à signaler (ou message nettoyé), 1 un commit vérifié
# contient une mention d'agent, 2 usage ou erreur.
#
# MLXL3_AWK choisit l'implémentation d'awk (tests). Le script reste en sh POSIX
# et en awk POSIX pour tourner aussi bien sur macOS que sur Linux.
set -eu

awk_bin=${MLXL3_AWK:-awk}

# Programme awk commun. mode=filter réécrit le message ; mode=lines n'imprime
# que les lignes reconnues. Tout ce qui suit la ligne de ciseaux de
# `git commit -v` (le diff, ignoré par git) est recopié tel quel.
# shellcheck disable=SC2016
attribution_awk='
function blank(line) {
    return line ~ /^[ \t\r]*$/
}
function agent(line,    s) {
    s = tolower(line)
    sub(/\r$/, "", s)
    if (s ~ /^[ \t]*co-authored-by[ \t]*:/)
        return s ~ agent_email
    return s ~ agent_generated
}
BEGIN {
    agent_email = "<[^>]*(\\[bot\\]@users\\.noreply\\.github\\.com|[0-9]+\\+copilot@users\\.noreply\\.github\\.com|noreply@anthropic\\.com|(codex|noreply)@openai\\.com|cursoragent@cursor\\.com|noreply@aider\\.chat|@devin\\.ai|@cognition\\.ai|openhands@all-hands\\.dev|amp@ampcode\\.com|agent@warp\\.dev|noreply@opencode\\.ai)>"
    agent_generated = "^[^a-z0-9]*generated (with|by) \\[?(claude|devin|codex|cursor|copilot|aider|openhands|amp|opencode|gemini|jules|warp)([^a-z0-9]|$)"
    n = 0
    cut = 0
}
cut {
    kept[++n] = $0
    next
}
/^[^ ]* -+ >8 -+$/ {
    cut = n + 1
    kept[++n] = $0
    next
}
agent($0) {
    if (mode == "lines")
        print
    next
}
{
    kept[++n] = $0
}
END {
    if (mode == "lines")
        exit
    last = cut ? cut - 1 : n
    while (last > 0 && blank(kept[last]))
        last--
    previous_blank = 0
    for (i = 1; i <= last; i++) {
        if (blank(kept[i]) && previous_blank)
            continue
        print kept[i]
        previous_blank = blank(kept[i])
    }
    if (cut)
        for (i = cut; i <= n; i++)
            print kept[i]
}
'

run_awk() {
    LC_ALL=C "$awk_bin" -v mode="$1" "$attribution_awk"
}

usage() {
    cat >&2 <<'USAGE'
usage : agent-attribution.sh strip FICHIER
        agent-attribution.sh filter < MESSAGE
        agent-attribution.sh lines < MESSAGE
        agent-attribution.sh check ARGUMENTS-DE-GIT-REV-LIST...
USAGE
    exit 2
}

# Annotation dans GitHub Actions, message lisible ailleurs.
report() { # niveau (error|warning) titre message
    if [ "${GITHUB_ACTIONS:-}" = true ]; then
        printf '::%s title=%s::%s\n' "$1" "$2" "$(printf '%s' "$3" | sed 's/%/%25/g')"
    elif [ "$1" = error ]; then
        printf 'erreur : %s : %s\n' "$2" "$3"
    else
        printf 'avertissement : %s : %s\n' "$2" "$3"
    fi
}

strip_file() {
    file=$1
    if [ ! -f "$file" ]; then
        echo "agent-attribution : fichier introuvable : $file" >&2
        exit 2
    fi
    removed=$(run_awk lines < "$file")
    # Rien à retirer : le fichier reste identique, octet pour octet.
    [ -n "$removed" ] || return 0
    tmp=$(mktemp "${TMPDIR:-/tmp}/mlxl3-commit-msg.XXXXXX")
    trap 'rm -f "$tmp"' EXIT
    run_awk filter < "$file" > "$tmp"
    cat "$tmp" > "$file"
    echo "agent-attribution : mention(s) d'agent retirée(s) du message :" >&2
    printf '%s\n' "$removed" | sed 's/^/  /' >&2
}

check_commits() {
    if ! commits=$(git rev-list "$@"); then
        echo "agent-attribution : plage de commits invalide : $*" >&2
        exit 2
    fi
    status=0
    count=0
    for sha in $commits; do
        count=$((count + 1))
        short=$(git rev-parse --short "$sha")
        hits=$(git log -1 --format=%B "$sha" | run_awk lines)
        if [ -n "$hits" ]; then
            status=1
            report error "Mention d'agent dans le commit $short" \
                "$(git log -1 --format=%s "$sha") -- corriger le message (git commit --amend ou rebase de la branche) ; ligne(s) : $(printf '%s' "$hits" | tr '\n' ' ')"
        fi
        # Un commit écrit par un agent n'a pas de trailer, mais un squash merge
        # GitHub en ajouterait un pour son auteur.
        author=$(git log -1 --format='%an <%ae>' "$sha")
        if [ -n "$(printf 'Co-authored-by: %s\n' "$author" | run_awk lines)" ]; then
            report warning "Commit $short écrit par un agent" \
                "auteur $author -- un squash merge ajouterait Co-authored-by pour lui ; préférer un merge commit ou un rebase"
        fi
    done
    if [ "$count" -eq 0 ]; then
        echo "Aucun commit à vérifier."
    elif [ "$status" -eq 0 ]; then
        echo "Aucune mention d'agent dans $count commit(s)."
    fi
    return "$status"
}

[ $# -ge 1 ] || usage
command=$1
shift
case $command in
    strip)
        [ $# -eq 1 ] || usage
        strip_file "$1"
        ;;
    filter)
        [ $# -eq 0 ] || usage
        run_awk filter
        ;;
    lines)
        [ $# -eq 0 ] || usage
        run_awk lines
        ;;
    check)
        [ $# -ge 1 ] || usage
        check_commits "$@"
        ;;
    *)
        usage
        ;;
esac
