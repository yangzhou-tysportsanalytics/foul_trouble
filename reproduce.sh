#!/bin/sh
# Repeat the analyses from the records in data/ and compare them with results/. About 20 minutes on one core, 5 GB of memory.
#   sh reproduce.sh             every analysis except the long simulations
#   sh reproduce.sh quick       the main analysis, Table 2 and Figure 1 (a few minutes)
# README.md gives the commands for the simulations and for rebuilding the records.
set -e
cd "$(dirname "$0")/code"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
python=${PYTHON:-python3}

$python main_analysis.py
if [ "$1" != quick ]; then
    for script in further_checks fifth_foul five_foul fixed_time selection repeated_sequences descriptives conditional_logit team_slopes all_opportunities transfer; do
        echo "== $script"
        $python $script.py
    done
    $python selection.py simulate
    $python diagnostics_simulation.py summary
    $python pair_model_simulation.py summary
    $python all_opportunities_simulation.py summary
    $python tables.py > /dev/null
else
    $python tables.py 2
fi
$python figure1.py
$python compare_results.py
