import re
from collections import Counter
from datetime import datetime
import plotly.graph_objects as go

# This script is used to plot the frequency of species in the FASTA file
# It is used to check if the FASTA file is balanced


def parse_species_from_fasta(fasta_file: str) -> list[str]:
    """Parse species names from FASTA headers.

    Expects headers to contain "Schistosoma <Species>" and captures the word after.
    If not found, labels as 'unknown'.
    """
    species_list: list[str] = []
    with open(fasta_file, "r", encoding="utf-8") as fasta:
        for line in fasta:
            line = line.strip()
            if line.startswith(">"):
                match = re.search(r"Schistosoma\s+(\w+)", line)
                if match:
                    species_list.append(match.group(1))
                else:
                    species_list.append("unknown")
    return species_list


def plot_species_frequency_histogram(species_list: list[str], output_file: str = "species_frequency.html") -> str:
    """Create and save an interactive bar chart of species frequencies.

    Returns the final output filename written (with timestamp suffix).
    """
    counts = Counter(species_list)
    # Sort by descending frequency, then alphabetically
    sorted_items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    species_names = [f"S. {name}" for name, _ in sorted_items]
    species_counts = [count for _, count in sorted_items]

    fig = go.Figure(
        data=[
            go.Bar(
                x=species_names,
                y=species_counts,
                text=species_counts,
                textposition="auto",
                hovertemplate="%{x}<br>Count: %{y}<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title="Schistosoma Species Frequency",
        xaxis_title="Species",
        yaxis_title="Count",
        width=1200,
        height=700,
        bargap=0.2,
        margin=dict(l=60, r=40, t=80, b=140),
    )
    fig.update_xaxes(tickangle=45)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if "." in output_file:
        base, ext = output_file.rsplit(".", 1)
        final_output = f"{base}_{timestamp}.{ext}"
    else:
        final_output = f"{output_file}_{timestamp}"

    fig.write_html(final_output)
    return final_output


if __name__ == "__main__":
    fasta_path = "RF03160.fa.txt"
    species = parse_species_from_fasta(fasta_path)
    if not species:
        print("No species found in the FASTA file headers.")
    else:
        out_file = plot_species_frequency_histogram(species, output_file="species_frequency.html")
        print(f"Species frequency histogram saved as {out_file}")

