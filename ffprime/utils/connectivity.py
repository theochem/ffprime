import re
from math import isfinite

def parse_gaussian_connectivities(logfile):
    """Extract bonds and angles with equilibrium values from a Gaussian .log file."""
    with open(logfile, "r") as f:
        text = f.read()

    # Find the Optimized Parameters section
    matches = re.findall(r"Optimized Parameters[\s\S]+?(-{10,}[\s\S]+?)(?:\n\s*\n|\Z)", text)
    if not matches:
        raise ValueError("Could not find Optimized Parameters section in log file.")

    section = matches[-1]  # Use the last occurrence

    # Pattern: R(i,j) <spaces> value
    bond_pattern = re.compile(r"R\((\d+),(\d+)\)\s+([-\d\.Ee]+)")
    angle_pattern = re.compile(r"A\((\d+),(\d+),(\d+)\)\s+([-\d\.Ee]+)")

    bonds = []
    angles = []


    for b in bond_pattern.finditer(section):
        i, j = int(b.group(1))-1, int(b.group(2))-1
        bonds.append([i, j, float(b.group(3))])  
    for a in angle_pattern.finditer(section):
        i, j, k = int(a.group(1))-1, int(a.group(2))-1, int(a.group(3))-1
        angles.append([i, j, k, float(a.group(4))])  

    return bonds, angles


def parse_orca_connectivities(log_file):
    """Read bond and angle values from the last ORCA Optimized Parameters table.

    Returns:
        (bonds, angles), where each bond is [atom1, atom2, length]
        and each angle is [atom1, atom2, atom3, angle].
        Returns None if the file has no matching parameter rows.
    """
    bond_entries = []
    angle_entries = []

    with open(log_file, encoding="utf-8", errors="replace") as input_file:
        log_text = input_file.read()
    heading_matches = list(re.finditer(r"Optimized Parameters", log_text, re.I))
    if not heading_matches:
        return None

    # Use the last occurrence
    parameter_section = log_text[heading_matches[-1].end():]

    # Match a bond or angle row and capture its type, atom definition, and numeric values.
    row_pattern = re.compile(r"^\s*\d+\.\s*([BA])\(([^)]*)\)\s*(.*?)\s*$", re.I)
    atom_pattern = re.compile(r"[A-Za-z]{1,3}\s+(\d+)")
    number_pattern = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?")

    for line in parameter_section.splitlines():
        row_match = row_pattern.match(line)
        if not row_match:
            if bond_entries or angle_entries:
                break
            continue

        parameter_type, atom_definition, value_text = row_match.groups()

        # Read the atom indices listed inside B(...) or A(...).
        atom_indices = [int(index)for index in atom_pattern.findall(atom_definition)]

        # Bonds use two atom indices; angles use three.
        expected_atom_count = 2 if parameter_type.upper() == "B" else 3
        numeric_values = number_pattern.findall(value_text)

        if len(atom_indices) != expected_atom_count or not numeric_values:
            raise ValueError(f"Invalid ORCA optimized parameter row: {line!r}")

        # Convert Fortran-style D exponents to a format Python understands.
        parameter_value = float(numeric_values[-1].replace("D", "E").replace("d", "e"))
        if not isfinite(parameter_value):
            raise ValueError(f"Non-finite ORCA optimized parameter: {line!r}")

        if parameter_type.upper() == "B":
            bond_entries.append([*atom_indices, parameter_value])
        else:
            angle_entries.append([*atom_indices, parameter_value])

    return (bond_entries, angle_entries) if bond_entries or angle_entries else None

# Example usage:
# bonds, angles= parse_gaussian_connectivities("examples/lig.log")
# bonds, angles= parse_orca_connectivities("examples/water_orca.out")
# print("Bonds:", bonds)
# print("Angles:", angles)