"""
graphene_starter.py
===================
Scaffold for a monolayer graphene tight-binding model (NumPy/SciPy/Matplotlib).

PURPOSE
-------
This file is a STARTING POINT, not a solution. Every function below is a stub
that raises NotImplementedError. Each stub has a docstring with:

    GOAL        what the function must do
    LEARN       concepts to understand BEFORE asking an AI to write it
    HINTS       nudges on structure/conventions (not the answer)
    VALIDATE    checks you can run to decide whether the code is correct

WORKFLOW FOR EACH SECTION
-------------------------
1. Read the LEARN items and be able to explain the physics in your own words.
2. Prompt an AI to implement the function. Paste the docstring so it knows the
   conventions used in the rest of the file.
3. Run the VALIDATE checks. Do not accept code that you cannot explain line by line.
4. Record the conventions you chose (see "Conventions" below) in a shared doc.

CONVENTIONS (decide once as a team, then keep fixed everywhere)
---------------------------------------------------------------
* Units: lengths in Angstrom, energies in eV, k in 1/Angstrom.
* Sublattice ordering: index 0 = A, index 1 = B.
* Bloch phase convention: choosee "atomic-position" gauge (phases use
  actual atom positions) and write it down. This matters a lot once you build twisted bilayers.
* Hamiltonian is H(k), a 2x2 complex Hermitian matrix for monolayer graphene.
  Keep functions general enough to accept an N x N matrix later (bilayers).

SUGGESTED SOURCES
-----------------
* Castro Neto et al., "The electronic properties of graphene", Rev. Mod. Phys. 81, 109 (2009).
* Wallace, "The Band Theory of Graphite", Phys. Rev. 71, 622 (1947) (the original).
* Any solid-state text's section on tight-binding / Bloch's theorem.
"""

from __future__ import annotations
from collections.abc import Callable

from matplotlib.axes import Axes
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.special import j0

# SciPy is not required for the monolayer, but is useful later
# (sparse eigensolvers, spatial.Delaunay for tetrahedron/triangle methods, etc.)
# from scipy import linalg, sparse, spatial


# =============================================================================
# SECTION 0: PARAMETERS
# =============================================================================
# Literature values; confirm them yourself against the sources above.
# Different papers use slightly different numbers, so record which you use.

A_LATTICE = 2.46     # graphene lattice constant [Angstrom]
A_CC = A_LATTICE / np.sqrt(3)   # carbon-carbon distance [Angstrom], ~1.42
Z_EFF = 3.25       # carbon's effective nuclear charge
R_CUTOFF = 0.65     # carbon's cutoff radius for pseudopotential [Angstrom]
COULUMB_CONSTANT = 14.4     # coulumb's constant [eV * Angstrom]
ALPHA = 1.5          # dampening factor [1 / Angstrom]
M_E = 5.68563E-32    # mass of electron [eV * s^2 / Angstrom^2]
RY_TO_EV = 13.60569     # conversion of Rydberg to eV [eV / Ry]
BOHR_TO_A = 0.529177    # conversion of Bohr to Angstrom [A / Bohr]
T_HOP = 2.7          # nearest-neighbor hopping magnitude [eV]; papers use ~2.7-3.1
                     # Question: what sign convention do you use for the hopping,
                     # and does the sign change the band structure?
T_PRIME = 0.0        # next-nearest-neighbor hopping [eV]; start at 0, add later
HBAR_EV_S = 6.582119569e-16     # hbar in eV*s (for converting Fermi velocity)


# =============================================================================
# SECTION 1: REAL-SPACE LATTICE
# =============================================================================
def get_lattice_vectors(a: float = A_LATTICE) -> np.ndarray:
    """
    GOAL
        Return the two primitive lattice vectors a1, a2 as a (2, 2) array
        (each row is a vector, in Angstrom).

    LEARN
        - Honeycomb lattice = triangular Bravais lattice + 2-atom basis.
        - Why graphene is NOT a Bravais lattice itself.
        - Many valid choices of (a1, a2) exist (60 vs 120 degree angle).
          The choice changes the labels of reciprocal vectors/high-symmetry points.

    HINTS
        - Pick a1 along x for simplicity.
        - |a1| = |a2| = a.
        - State your angle choice in a comment.

    VALIDATE
        - |a1| == |a2| == a
        - Angle between them is 60 or 120 degrees
        - Unit cell area should equal (sqrt(3)/2) * a**2 (~5.24 A^2)
    """
    # along x-axis
    return np.array([[a, 0], [a / 2, np.sqrt(3) * a / 2]])


def get_basis_positions(a: float = A_CC) -> np.ndarray:
    """
    GOAL
        Return the positions of the A and B atoms inside the unit cell as a
        (2, 2) array (row 0 = A, row 1 = B), in Angstrom.

    LEARN
        - What a "basis" is and why there are two carbon atoms per cell.
        - Where A sits relative to B (the B atom lies at a specific fraction
          along a1 + a2, depending on your angle choice).

    HINTS
        - Put A at the origin.
        - Distance from A to its nearest B must equal A_CC.

    VALIDATE
        - |B - A| for the nearest-neighbor pair == A_CC
        - Each A has exactly 3 nearest B neighbors (see next function)
    """
    # first atom in center
    # second atom right above
    return np.array([[0, 0], [0, a]])

def get_nearest_neighbor_vectors(a: float = A_CC) -> np.ndarray:
    """
    GOAL
        Return the 3 vectors pointing from an A atom to its 3 nearest B
        neighbors, shape (3, 2), in Angstrom.

    LEARN
        - Each A atom has 3 nearest neighbors, all on sublattice B, at 120 deg
          to each other.
        - These vectors (not the lattice vectors) go into the nearest-neighbor
          hopping term of H(k).

    HINTS
        - Build them from your basis and lattice vectors (A->B in the same cell
          plus A->B in neighboring cells), OR directly from A_CC and angles.
          Do both and check they agree.
        - Sum of the three vectors should be ~zero. Why?

    VALIDATE
        - All three have length A_CC
        - They sum to zero
        - Angles between them are 120 degrees
    """
    # first points up, second points left, third points right
    return np.array([[0, a], [-np.sqrt(3) * a / 2, - a / 2], [np.sqrt(3) * a / 2, - a / 2]])


def plot_real_space_lattice(ax: Axes,
                            n_cells: int = 4) -> None:
    """
    GOAL
        Plot an n_cells x n_cells patch of the honeycomb lattice: A atoms in one
        color, B atoms in another, bonds drawn between nearest neighbors, and
        the unit cell outlined.

    LEARN
        - Visual sanity check: if the picture isn't a honeycomb, nothing
          downstream can be trusted.

    HINTS
        - Use plt.gca().set_aspect("equal") or the lattice will look distorted.
        - Reuse get_lattice_vectors / get_basis_positions / get_nearest_neighbor_vectors.

    VALIDATE
        - Hexagons (not squashed), every atom has 3 bonds (except edges)
    """
    # n_cells elements if row is even (have placeholder)
    # n_cells + 1 elements if row is odd 
    a_points = [np.empty((1 + n_cells, 2)) for row in range(1 + n_cells)]
    b_points = [np.empty((1 + n_cells, 2)) for row in range(1 + n_cells)]

    go_right, go_up = get_lattice_vectors(A_LATTICE)

    a_curr_pos = np.array([0, 0]) + go_up

    for row, n in enumerate(a_points):
        n[0] = a_curr_pos

        if row % 2 == 0:
            a_curr_pos -= go_up
        else:
            a_curr_pos += go_right - go_up

    for ind, row in enumerate(a_points):
        for indx in range(1, len(row)):
            if indx == len(row) - 1 and ind % 2 == 0:
                row[indx] = np.array([np.nan, np.nan])
            else:
                row[indx] = row[indx - 1] + go_right

    a_points = np.array(a_points)

    b_curr_pos = np.array([0, 0]) + get_basis_positions(A_CC)[1]

    for row, n in enumerate(b_points):
        n[0] = b_curr_pos

        if n_cells % 2 == 0 and row == len(b_points) - 2:
            b_curr_pos += go_right - go_up
        else:
            if row % 2 == 1:
                b_curr_pos -= go_up
            else:
                b_curr_pos += go_right - go_up
            
    for ind, row in enumerate(b_points):
        for indx in range(1, len(row)):
            if ind == len(b_points) - 1 and n_cells % 2 == 0 and indx >= len(row) - 2:
                row[indx] = np.array([np.nan, np.nan])
            elif indx == len(row) - 1 and ind % 2 == 1:
                row[indx] = np.array([np.nan, np.nan])
            else:
                row[indx] = row[indx - 1] + go_right

    b_points = np.array(b_points)

    for x, y in a_points.reshape((-1, 2)):
        ax.plot(x, y, "ro")

    for x, y in b_points.reshape((-1, 2)):
        ax.plot(x, y, "bo")

    up_n, left_n, right_n = get_nearest_neighbor_vectors(A_CC)

    for ind, row in enumerate(a_points):
        row = row[~np.isnan(row).all(axis=-1)]
        for indx in range(len(row)):
            origin = row[indx]
            if ind == 0:
                left_neighbor = origin + left_n
                right_neighbor = origin + right_n
                ax.plot([origin[0], left_neighbor[0]], [origin[1], left_neighbor[1]], '-', marker=None, color="black")
                ax.plot([origin[0], right_neighbor[0]], [origin[1], right_neighbor[1]], '-', marker=None, color="black")
            elif ind == len(a_points) - 1 or ind % 2 == 1:
                if indx == 0:
                    up_neighbor = origin + up_n
                    right_neighbor = origin + right_n
                    ax.plot([origin[0], up_neighbor[0]], [origin[1], up_neighbor[1]], '-', marker=None, color="black")
                    ax.plot([origin[0], right_neighbor[0]], [origin[1], right_neighbor[1]], '-', marker=None, color="black")
                elif indx == len(row) - 1:
                    up_neighbor = origin + up_n
                    left_neighbor = origin + left_n
                    ax.plot([origin[0], up_neighbor[0]], [origin[1], up_neighbor[1]], '-', marker=None, color="black")
                    ax.plot([origin[0], left_neighbor[0]], [origin[1], left_neighbor[1]], '-', marker=None, color="black")
                else:
                    up_neighbor = origin + up_n
                    left_neighbor = origin + left_n
                    right_neighbor = origin + right_n
                    ax.plot([origin[0], up_neighbor[0]], [origin[1], up_neighbor[1]], '-', marker=None, color="black")
                    ax.plot([origin[0], left_neighbor[0]], [origin[1], left_neighbor[1]], '-', marker=None, color="black")
                    ax.plot([origin[0], right_neighbor[0]], [origin[1], right_neighbor[1]], '-', marker=None, color="black")
            else:
                    up_neighbor = origin + up_n
                    left_neighbor = origin + left_n
                    right_neighbor = origin + right_n
                    ax.plot([origin[0], up_neighbor[0]], [origin[1], up_neighbor[1]], '-', marker=None, color="black")
                    ax.plot([origin[0], left_neighbor[0]], [origin[1], left_neighbor[1]], '-', marker=None, color="black")
                    ax.plot([origin[0], right_neighbor[0]], [origin[1], right_neighbor[1]], '-', marker=None, color="black")

    ax.set_title("Real Space Lattice")
    plt.gca().set_aspect("equal")

# =============================================================================
# SECTION 2: RECIPROCAL LATTICE AND BRILLOUIN ZONE
# =============================================================================
def get_reciprocal_vectors(lattice_vectors: np.ndarray) -> np.ndarray:
    """
    GOAL
        Return reciprocal lattice vectors b1, b2, shape (2, 2), in 1/Angstrom,
        computed from the real-space lattice vectors.

    LEARN
        - Definition: a_i . b_j = 2*pi*delta_ij.
        - Why electronic states are labeled by k within the first Brillouin zone.
        - The reciprocal lattice of a hexagonal lattice is also hexagonal, but
          rotated by 30 degrees relative to the real-space one.

    HINTS
        - Do it generally with matrix inversion rather than hard-coding formulas,
          so it still works for rotated/twisted lattices later.
        - Be careful with transposes. Check the defining relation numerically.

    VALIDATE
        - a_i . b_j == 2*pi*delta_ij (use np.allclose)
        - |b1| == |b2| == 4*pi / (sqrt(3) * a)
    """
    A = lattice_vectors.T
    A_inv = np.linalg.inv(A)

    B_T = 2 * np.pi * A_inv.T
    return B_T.T


def get_high_symmetry_points(reciprocal_vectors: np.ndarray) -> dict[str, np.ndarray]:
    """
    GOAL
        Return a dict with 2D k-points for 'Gamma', 'K', "K'", and 'M'
        (in 1/Angstrom).

    LEARN
        - Γ = zone center; M = midpoint of a BZ edge; K and K' = BZ corners.
        - There are six corners, but only two are inequivalent (K and K').
          Why? (Hint: which corners differ by a reciprocal lattice vector?)
        - The Dirac points live at K and K'.

    HINTS
        - Their coordinates depend on your lattice-vector orientation. Derive
          them for your convention rather than copying from a paper using a
          different orientation.
        - |K| = 4*pi / (3a) measured from Gamma.

    VALIDATE
        - |K - Gamma| == 4*pi/(3a)
        - |M - Gamma| == 2*pi/(sqrt(3)*a)
        - K and K' are NOT related by a reciprocal lattice vector
        - K and K' ARE related to each other by inversion (K' = -K)
    """
    b1, b2 = reciprocal_vectors
    M_coords = (b1 + b2) / 2

    return {"Gamma": np.array([0, 0]), "M": M_coords,
            "K": b1 / 3 + 2 * b2 / 3,
            "K'": 2 * b1 / 3 + b2 / 3}


def plot_brillouin_zone(ax: Axes, 
                        reciprocal_vectors: np.ndarray,
                        points: dict[str, np.ndarray]) -> None:
    """
    GOAL
        Draw the hexagonal first Brillouin zone, the reciprocal vectors, and
        label the high-symmetry points.

    LEARN
        - The BZ is the Wigner-Seitz cell of the reciprocal lattice.

    HINTS
        - Option 1: hexagon vertices from the six K-type points.
        - Option 2: scipy.spatial.Voronoi on a reciprocal lattice patch (more
          general, and reusable when you build moire BZs).

    VALIDATE
        - Labeled points sit at the hexagon's center, corners, and edge midpoints.
    """
    ax.plot([0, reciprocal_vectors[0][0]], [0, reciprocal_vectors[0][1]], "r-")
    ax.plot([0, reciprocal_vectors[1][0]], [0, reciprocal_vectors[1][1]], "r-")

    angle = 2 * np.pi / 6
    rotation_matrix = np.array([[np.cos(angle), -np.sin(angle)],
                                [np.sin(angle), np.cos(angle)]])
    
    M1 = points["M"]
    M2 = rotation_matrix @ M1
    M3 = rotation_matrix @ M2
    M4 = rotation_matrix @ M3
    M5 = rotation_matrix @ M4
    M6 = rotation_matrix @ M5

    K1 = points["K"]
    K2 = K1 - reciprocal_vectors[1]
    K3 = K2 - reciprocal_vectors[0]

    K1_p = points["K'"]
    K2_p = K1_p - reciprocal_vectors[0]
    K3_p = K2_p - reciprocal_vectors[1]

    M_points = [M1, M2, M3, M4, M5, M6]
    K_points = [K1, K2, K3]
    K_p_points = [K1_p, K2_p, K3_p]

    for M in M_points:
        ax.plot(*M, "go")

    for K in K_points:
        ax.plot(*K, "ro")

    for K_p in K_p_points:
        ax.plot(*K_p, "bo")

    ax.plot([K1[0], K1_p[0]], [K1[1], K1_p[1]], '-', marker=None, color="black")
    ax.plot([K1_p[0], K2[0]], [K1_p[1], K2[1]], '-', marker=None, color="black")
    ax.plot([K2[0], K3_p[0]], [K2[1], K3_p[1]], '-', marker=None, color="black")
    ax.plot([K3_p[0], K3[0]], [K3_p[1], K3[1]], '-', marker=None, color="black")
    ax.plot([K3[0], K2_p[0]], [K3[1], K2_p[1]], '-', marker=None, color="black")
    ax.plot([K2_p[0], K1[0]], [K2_p[1], K1[1]], '-', marker=None, color="black")

    ax.annotate("b1", reciprocal_vectors[0], textcoords="offset points", xytext=(5, 5), ha="center")
    ax.annotate("b2", reciprocal_vectors[1], textcoords="offset points", xytext=(5, 5), ha="center")
    ax.annotate("M", M1, textcoords="offset points", xytext=(5, 5), ha="center")
    ax.annotate("K", K1, textcoords="offset points", xytext=(5, 5), ha="center")
    ax.annotate("K'", K1_p, textcoords="offset points", xytext=(5, 5), ha="center")

    ax.set_title("Brillouin Zone")
    plt.gca().set_aspect("equal")

def create_lattice_plots(title: str,
                         n: int) -> None:
    fig = plt.figure(figsize=(12, 5))
    gs = fig.add_gridspec(3, 7)

    reciprocal_vectors = get_reciprocal_vectors(get_lattice_vectors(A_LATTICE))
    hsp = get_high_symmetry_points(reciprocal_vectors)

    ax_real_space = fig.add_subplot(gs[:, :4])

    plot_real_space_lattice(ax_real_space, n)

    ax_brillouin_zone = fig.add_subplot(gs[:, 4:])

    plot_brillouin_zone(ax_brillouin_zone, reciprocal_vectors, hsp)

    plt.subplots_adjust(left=0.10, right=0.95, top=0.85, bottom=0.10)
    plt.suptitle(title)

# =============================================================================
# SECTION 3: NEARLY-FREE ELECTRON HAMILTONIAN
# =============================================================================
def get_structure_factor(G: np.ndarray):
    d1, d2 = get_basis_positions(A_CC)
    return np.exp(complex(0, -np.dot(G, d1))) + np.exp(complex(0, -np.dot(G, d2)))

def get_structure_factor_bohr(G: np.ndarray):
    d1, d2 = get_basis_positions(A_CC) / BOHR_TO_A
    return np.exp(complex(0, -np.dot(G, d1))) + np.exp(complex(0, -np.dot(G, d2)))

def get_v0(r: float) -> float:
    alpha1 = 0.0396
    alpha2 = 1.41
    alpha3 = 0.3461

    C1 = -0.3682
    C2 = -1.736
    C3 = -1.571

    return C1 * np.exp(-alpha1 * r ** 2) + C2 * np.exp(-alpha2 * r ** 2) + C3 * np.exp(-alpha3 * r ** 2)

def get_v0_fourier_coeff(G: np.ndarray) -> float:
    integrand = lambda r : get_v0(r) * j0(np.linalg.norm(G) * r) * r

    val, _ = quad(integrand, 0, np.inf, limit=800)

    atomic_form_factor = val * 2 * np.pi / (3 * np.sqrt(3) * A_CC ** 2 / 2)

    d1, d2 = get_basis_positions(A_CC) / BOHR_TO_A

    structure_factor = np.exp(complex(0, -np.dot(G, d1))) + np.exp(complex(0, -np.dot(G, d2)))

    return atomic_form_factor * structure_factor

def get_short_range_correction_fourier_coeff(z: float, G: np.ndarray) -> float:
    S_G = get_structure_factor_bohr(G)

    alpha0 = 2.07
    alpha2 = 1.41

    C1 = 2.0372
    C2 = -16.164
    C3 = 13.912
    C4 = -2.8969
    P1 = 0.04494
    P2 = -0.00574
    P3 = 0.000224

    F_S = (1 + C1 * z ** 2 + C2 * z ** 4 + C3 * z ** 6 + C4 * z ** 8) * np.exp(- alpha0 * z ** 2)
    D_S =  (P1 * np.linalg.norm(G) ** 2 + P2 * np.linalg.norm(G) ** 4 + P3 * np.linalg.norm(G) ** 6) * np.exp(- np.linalg.norm(G) ** 2 / (4 * alpha2))

    return F_S * D_S * S_G

def get_long_range_correction_fourier_coeff(z: float, G: np.ndarray) -> float:
    S_G = get_structure_factor_bohr(G)

    alpha0 = 2.07
    alpha2 = 1.41

    C1 = 2.6251
    C2 = -5.6668
    C3 = 2.1280
    C4 = 1.0239
    P1 = -0.165
    P2 = 0.03132
    P3 = -0.002615

    F_S = (1 + C1 * z ** 2 + C2 * z ** 4 + C3 * z ** 6 + C4 * z ** 8) * np.exp(- alpha0 * z ** 2)
    D_S =  (P1 * np.linalg.norm(G) ** 2 + P2 * np.linalg.norm(G) ** 4 + P3 * np.linalg.norm(G) ** 6) * np.exp(- np.linalg.norm(G) ** 2 / (4 * alpha2))

    return F_S * D_S * S_G

def get_bond_charge_potential_contribition(r: float) -> float:
    C0 = -0.1727
    C1 = 1.5253
    C2 = -6.4817
    C3 = 11.5249
    C4 = -5.0681
    alpha = 3.0053

    return C0 * r ** 0 * np.exp(-alpha * r ** 2) + C1 * r ** 2 * np.exp(-alpha * r ** 2) + C2 * r ** 4 * np.exp(-alpha * r ** 2) + C3 * r ** 6 * np.exp(-alpha * r ** 2) + C4 * r ** 8 * np.exp(-alpha * r ** 2)

def get_bond_charge_fourier_coeff(G: np.ndarray) -> float:
    integrand = lambda r : get_bond_charge_potential_contribition(r) * j0(np.linalg.norm(G) * r) * r

    val, _ = quad(integrand, 0, np.inf, limit=800)

    atomic_form_factor = val * 2 * np.pi / (3 * np.sqrt(3) * A_CC ** 2 / 2)

    d1, d2 = get_basis_positions(A_CC) / BOHR_TO_A

    structure_factor = np.exp(complex(0, -np.dot(G, d1))) + np.exp(complex(0, -np.dot(G, d2)))

    return atomic_form_factor * structure_factor

def get_local_potential_fourier_coeff(G: np.ndarray) -> float:
    G = G * BOHR_TO_A
    if np.linalg.norm(G) < 4:
        return (get_v0_fourier_coeff(G) * BOHR_TO_A ** 2 + get_long_range_correction_fourier_coeff(0, G) + get_bond_charge_fourier_coeff(G) * BOHR_TO_A ** 2) * RY_TO_EV
    else:
        return (get_v0_fourier_coeff(G) * BOHR_TO_A ** 2 + get_short_range_correction_fourier_coeff(0, G) + get_bond_charge_fourier_coeff(G) * BOHR_TO_A ** 2) * RY_TO_EV

def get_kinetic_energy(k: np.ndarray) -> float:
    return HBAR_EV_S ** 2 * np.sum(k ** 2, axis=-1) / (2 * M_E)

def NFE_build_hamiltonian_7_terms(k: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    V = get_local_potential_fourier_coeff

    V_const = np.array([[0,             V(-(b1 + b2)),     V(-b1),          V(-b2),          V(b1 + b2),       V(b1),          V(b2)], 
                        [V(b1 + b2),    0,                 V(b2),           V(b1),           V(2 * (b1 + b2)), V(2 * b1 + b2), V(b1 + 2 * b2)], 
                        [V(b1),         V(-b2),            0,               V(b1 - b2),      V(2 * b1 + b2),   V(2 * b1),      V(b1 + b2)],
                        [V(b2),         V(-b1),            V(b2 - b1),      0,               V(b1 + 2 * b2),   V(b1 + b2),     V(2 * b2)],
                        [V(-(b1 + b2)), V(-2 * (b1 + b2)), V(-2 * b1 - b2), V(-b1 - 2 * b2), 0,                V(-b2),         V(-b1)],
                        [V(-b1),        V(-2 * b1 - b2),   V(-2 * b1),      V(-(b1 + b2)),   V(b2),            0,              V(-b1 + b2)],
                        [V(-b2),        V(-b1 - 2 * b2),   V(-(b1 + b2)),   V(-2 * b2),      V(b1),            V(b1 - b2),     0]])

    H = np.empty(k.shape[:-1] + (7, 7), dtype=complex)

    H[...] = V_const
    H[..., 0, 0] = get_kinetic_energy(k)
    H[..., 1, 1] = get_kinetic_energy(k - (b1 + b2))
    H[..., 2, 2] = get_kinetic_energy(k - b1)
    H[..., 3, 3] = get_kinetic_energy(k - b2)
    H[..., 4, 4] = get_kinetic_energy(k + (b1 + b2))
    H[..., 5, 5] = get_kinetic_energy(k + b1)
    H[..., 6, 6] = get_kinetic_energy(k + b2)

    return H

def NFE_build_hamiltonian_3_terms(k: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    V = get_local_potential_fourier_coeff

    V_const = np.array([[0,            V(-(b1 + b2)),  V(-b2)],
                        [V(b1 + b2),   0,              V(b1)],
                        [V(b2),        V(-b1),         0]])

    H = np.empty(k.shape[:-1] + (3, 3), dtype=complex)

    H[...] = V_const
    H[..., 0, 0] = get_kinetic_energy(k)
    H[..., 1, 1] = get_kinetic_energy(k - (b1 + b2))
    H[..., 2, 2] = get_kinetic_energy(k - b2)

    return H
# =============================================================================
# SECTION 4: TIGHT-BINDING HAMILTONIAN
# =============================================================================
def build_hamiltonian(k: np.ndarray,
                      t: float = T_HOP,
                      t_prime: float = T_PRIME) -> np.ndarray:
    """
    GOAL
        Return the 2x2 Bloch Hamiltonian H(k) of graphene for one k-point
        (k has shape (2,), in 1/Angstrom).

    LEARN
        - Tight-binding: electrons hop between neighboring carbon pz orbitals.
        - Bloch's theorem: a hop to a neighbor at displacement delta picks up a
          phase factor exp(i k . delta).
        - Why H(k) is 2x2 (one orbital per sublattice) and why the diagonal
          entries vanish when t' = 0.
        - Why the off-diagonal entries are complex conjugates (Hermiticity).
        - What changes when you add next-nearest-neighbor hopping t': it
          connects same-sublattice atoms, so it enters the DIAGONAL.

    HINTS
        - Sum over the 3 nearest-neighbor vectors from Section 1.
        - Fill H[0,1], then set H[1,0] from Hermiticity rather than re-deriving it.
        - Next-nearest neighbors are the 6 vectors that are lattice vectors
          of the form +-a1, +-a2, +-(a1-a2) (check for your angle choice).
        - Write the function so that it could accept an array of k-points
          (shape (N, 2)) and return (N, 2, 2). Vectorize with NumPy, no Python loops.

    VALIDATE
        - np.allclose(H, H.conj().T) for random k
        - Eigenvalues are exactly 0 at K and K' when t' = 0
        - Eigenvalues are +-3t at Gamma, and +-t at M (when t' = 0)
        - H(k + G) has the same eigenvalues as H(k) for a reciprocal vector G
          (the matrix itself may differ by a phase; why?)
    """
    raise NotImplementedError


def check_hamiltonian(t: float = T_HOP) -> None:
    """
    GOAL
        Run the VALIDATE checks from build_hamiltonian automatically and print
        PASS/FAIL for each. Treat this as your unit-test suite; extend it
        every time you find a bug.

    HINTS
        - Use assert np.allclose(...) or plain pytest functions.
        - Test at least: Hermiticity, Gamma/K/M energies, periodicity, particle-hole
          symmetry (spectrum symmetric about E = 0 when t' = 0), and that the
          result is unchanged under 60-degree rotation of k.
    """
    raise NotImplementedError


# =============================================================================
# SECTION 5: BAND STRUCTURE ALONG A PATH
# =============================================================================
def make_k_path(points_dict: dict[str, np.ndarray],
                points: list,
                n_per_segment: int = 100) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """
    GOAL
        Build a k-path through high-symmetry points, e.g. ['Gamma','K','M','Gamma'].
        Return:
            k_points  (N, 2)  the k-points along the path
            distances (N,)    cumulative distance along the path (x-axis for plots)
            tick_positions    list of distances at which each label sits

    LEARN
        - Why band structures are plotted along Gamma-K-M-Gamma instead of over
          the whole zone (symmetry makes it representative).

    HINTS
        - Avoid duplicating the shared endpoint of consecutive segments.
        - The x-axis should be physical distance, not point index, so segments
          of different length are drawn proportionally.

    VALIDATE
        - The path visits each labeled point exactly at the tick positions.
    """
    cum_dist = []
    k_path = []
    tick_pos = [0]

    for i in range(len(points))[1:]:
        start_point = points[i - 1]
        end_point = points[i]

        if i != len(points) - 1:
            k_path += list(np.linspace(points_dict[start_point], points_dict[end_point], num=n_per_segment, endpoint=False))
        else:
            k_path += list(np.linspace(points_dict[start_point], points_dict[end_point], num=n_per_segment, endpoint=True))

    for i in range(len(points))[1:]:
        start_point = points[i - 1]
        end_point = points[i]

        if i == 1:
            for k_point in list(np.linspace(points_dict[start_point], points_dict[end_point], num=n_per_segment, endpoint=False)):
                if len(cum_dist) == 0:
                    cum_dist += [0]
                else:
                    cum_dist += [cum_dist[-1] + np.linalg.norm(points_dict[start_point] - points_dict[end_point]) / n_per_segment]  
        elif i == len(points) - 1:
            for k_point in list(np.linspace(points_dict[start_point], points_dict[end_point], num=n_per_segment, endpoint=True)):
                cum_dist += [cum_dist[-1] + np.linalg.norm(points_dict[start_point] - points_dict[end_point]) / n_per_segment]
        else:
            for k_point in list(np.linspace(points_dict[start_point], points_dict[end_point], num=n_per_segment, endpoint=False)):
                cum_dist += [cum_dist[-1] + np.linalg.norm(points_dict[start_point] - points_dict[end_point]) / n_per_segment]  

        if i == len(points) - 1:
            tick_pos += [cum_dist[-1]]
        else:
            tick_pos += [cum_dist[-1] + np.linalg.norm(points_dict[start_point] - points_dict[end_point]) / n_per_segment]

    return (np.array(k_path), np.array(cum_dist), tick_pos)

def compute_bands(k_points: np.ndarray, H_builder: Callable[[np.ndarray, float], float]) -> np.ndarray:
    """
    GOAL
        Diagonalize H(k) at every k-point; return energies of shape (N, n_bands),
        sorted in ascending order.

    LEARN
        - What eigenvalues of H(k) mean physically (band energies E_n(k)).
        - Difference between np.linalg.eig, np.linalg.eigh, scipy.linalg.eigh.
          Why eigh for Hermitian matrices? What does it guarantee about
          ordering and reality of the eigenvalues?

    HINTS
        - np.linalg.eigh broadcasts over a stack of matrices (N, 2, 2), so no loop needed.
        - Also consider returning eigenvectors as an option; you will need
          them later (Berry curvature, wavefunctions, superconducting pairing).

    VALIDATE
        - Output is real, sorted along the band axis
        - Compare against the analytical result for t'=0 (see Castro Neto et al.).
          Code the analytic formula as a separate function and compare.
    """
    b1, b2 = get_reciprocal_vectors(get_lattice_vectors(A_LATTICE))
    H = H_builder(k_points, b1, b2)
    
    eigenvalues, eigenvectors = np.linalg.eigh(H)

    return eigenvalues

# def compute_bands(k_points: np.ndarray) -> np.ndarray:
#     """
#     GOAL
#         Diagonalize H(k) at every k-point; return energies of shape (N, n_bands),
#         sorted in ascending order.

#     LEARN
#         - What eigenvalues of H(k) mean physically (band energies E_n(k)).
#         - Difference between np.linalg.eig, np.linalg.eigh, scipy.linalg.eigh.
#           Why eigh for Hermitian matrices? What does it guarantee about
#           ordering and reality of the eigenvalues?

#     HINTS
#         - np.linalg.eigh broadcasts over a stack of matrices (N, 2, 2), so no loop needed.
#         - Also consider returning eigenvectors as an option; you will need
#           them later (Berry curvature, wavefunctions, superconducting pairing).

#     VALIDATE
#         - Output is real, sorted along the band axis
#         - Compare against the analytical result for t'=0 (see Castro Neto et al.).
#           Code the analytic formula as a separate function and compare.
#     """


#     raise NotImplementedError


def plot_band_structure(ax: Axes,
                        distances: np.ndarray,
                        energies: np.ndarray,
                        tick_positions: list[float],
                        tick_labels: list[str]) -> None:
    """
    GOAL
        Plot bands vs. path distance with labeled high-symmetry ticks, vertical
        lines at those ticks, a dashed line at E = 0, and axis labels with units.

    VALIDATE
        - Bands touch at E=0 at K. Total bandwidth is 6t.
        - Linear (cone-like) dispersion near K, not parabolic.
    """
    ax.plot(distances, energies[:, 0])
    ax.plot(distances, energies[:, 1])

    ax.set_title("2D Energy Bands")
    ax.set_xlabel("Distance (1/Angstrom)")
    ax.set_ylabel("Energy (eV)")
    ax.set_xticks(tick_positions, tick_labels)


# def find_bands(H_builder: Callable[[np.ndarray, float, float], np.ndarray]) 

# def NFE_find_fermi_level(H_builder: Callable[[np.ndarray, float, float], np.ndarray]) -> float:

def plot_band_surface_3d(ax: Axes,
                         H_builder: Callable[[np.ndarray, float, float], np.ndarray]) -> None:
    b1, b2 = get_reciprocal_vectors(get_lattice_vectors(A_LATTICE))
    x = np.linspace(-np.linalg.norm(b1), np.linalg.norm(b1), 100)
    y = np.linspace(-np.linalg.norm(b1), np.linalg.norm(b1), 100)
    X, Y = np.meshgrid(x, y)
    k_points = np.column_stack([X.ravel(), Y.ravel()])

    H = H_builder(k_points, b1, b2)
    Z, _ = np.linalg.eigh(H)

    Z1 = Z[:, 0].reshape(X.shape)
    Z2 = Z[:, 1].reshape(X.shape)

    surf1 = ax.plot_surface(X, Y, Z1, cmap="plasma", edgecolor="none", alpha=0.6)
    surf2 = ax.plot_surface(X, Y, Z2, cmap="viridis", edgecolor="none", alpha=0.6)

    hsp = get_high_symmetry_points(np.array([b1, b2]))

    ax.text(hsp["K"][0], hsp["K"][1], 0, "K", color="Black", fontsize=10)

    K2 = hsp["K"] - (b1 + b2)
    K3 = hsp["K"] - b2
    ax.text(K2[0], K2[1], 0, "K", color="Black", fontsize=10)
    ax.text(K3[0], K3[1], 0, "K", color="Black", fontsize=10)

    ax.text(hsp["K'"][0], hsp["K'"][1], 0, "K'", color="Black", fontsize=10)

    K2_p = hsp["K'"] - (b1 + b2)
    K3_p = hsp["K'"] - b1
    ax.text(K2_p[0], K2_p[1], 0, "K'", color="Black", fontsize=10)
    ax.text(K3_p[0], K3_p[1], 0, "K'", color="Black", fontsize=10)

    ax.set_title("3D Energy Bands")
    ax.set_xlabel("K_x (1/A)")
    ax.set_ylabel("K_y (1/A)")
    ax.set_zlabel("Energy (eV)")

# def plot_band_surface_3d(n_grid: int = 100, **ham_kwargs) -> None:
#     """
#     GOAL
#         Plot both bands as 3D surfaces E(kx, ky) over a region of the BZ to
#         visualize the Dirac cones.

#     HINTS
#         - A rectangular k-grid covering the BZ is fine for visualization.
#         - Use mpl_toolkits.mplot3d, or contour plots of E(kx, ky) as a simpler alternative.
#         - Zoom in on a single K point to see a clean cone.

#     VALIDATE
#         - Six cones at the BZ corners (K, K' alternate), touching at E=0.
#     """
#     raise NotImplementedError

def create_plots(title: str, H_builder: np.ndarray, high_symmetry_points_dict: dict[str, np.ndarray], high_symmetry_points):
    fig = plt.figure(figsize=(12, 5))
    gs = fig.add_gridspec(3, 7)

    ax_2d = fig.add_subplot(gs[:, :4])
    k_points, dist, tick_pos = make_k_path(high_symmetry_points_dict, high_symmetry_points, 100)

    energies = compute_bands(k_points, H_builder)
    plot_band_structure(ax_2d, dist, energies, tick_pos, high_symmetry_points)

    ax_3d = fig.add_subplot(gs[:, 4:], projection="3d")
    plot_band_surface_3d(ax_3d, H_builder)

    plt.subplots_adjust(left=0.10, right=0.95, top=0.85, bottom=0.10)
    plt.suptitle(title)


# =============================================================================
# SECTION 6: BRILLOUIN ZONE SAMPLING
# =============================================================================
def make_k_grid(reciprocal_vectors: np.ndarray, n1: int, n2: int) -> np.ndarray:
    """
    GOAL
        Generate a uniform n1 x n2 grid of k-points covering one reciprocal-lattice
        unit cell (Monkhorst-Pack style), returned as (n1*n2, 2) Cartesian k-points.

    LEARN
        - Why sampling in fractional coordinates (k = f1*b1 + f2*b2 with f in [0,1))
          covers the BZ exactly once, even though the parallelogram isn't the
          hexagon.
        - Gamma-centered vs. shifted grids, and why a shift can avoid
          sampling exactly on a Dirac point.

    HINTS
        - Use f = np.arange(n) / n (not linspace including 1, which duplicates points).

    VALIDATE
        - Number of points is n1*n2, no duplicates
        - Mean of H eigenvalues over the grid is ~0 (particle-hole symmetry)
    """
    reciprocal_vecs = get_reciprocal_vectors(get_lattice_vectors(A_LATTICE))
    hsp = get_high_symmetry_points(reciprocal_vecs)
    gamma = hsp["Gamma"]

    b1 = reciprocal_vecs[0]
    b2 = reciprocal_vecs[1]

    raise NotImplementedError




# =============================================================================
# SECTION 7: DENSITY OF STATES
# =============================================================================
def compute_dos(energies_grid: np.ndarray,
                energy_axis: np.ndarray,
                broadening: float = 0.05,
                method: str = "gaussian") -> np.ndarray:
    """
    GOAL
        Compute the density of states g(E) from band energies sampled on a uniform
        k-grid (energies_grid shape (N_k, n_bands)) on the points energy_axis.
        Normalize so that the integral of g(E) over all E equals the number of
        bands (states per unit cell), or equals 1 per band; state which.

    LEARN
        - DOS = number of states per unit energy per unit cell.
        - Why a histogram is noisy and why smearing (Gaussian/Lorentzian) helps.
        - Trade-off: too much broadening hides van Hove singularities; too little
          shows grid noise. How should broadening relate to k-grid density?
        - Alternatives: tetrahedron / linear-triangle method (more accurate, harder).

    HINTS
        - Start with a histogram (np.histogram), then add Gaussian smearing.
        - Gaussian smearing: sum over all k and bands of a Gaussian centered on E_nk.
          Vectorize in chunks if memory becomes a problem for large grids.

    VALIDATE
        - Integral over energy ≈ number of bands (np.trapz)
        - DOS is symmetric about E = 0 when t' = 0
        - DOS -> 0 linearly at E = 0 (Dirac point)
        - Peaks (van Hove singularities) at E = +-t
        - Result converges as the k-grid is refined; make a convergence plot
    """
    raise NotImplementedError


def plot_dos(energy_axis: np.ndarray, dos: np.ndarray) -> None:
    """
    GOAL
        Plot DOS vs energy (energy on x or y; if on y, it matches the band plot
        orientation so the two can be placed side by side with a shared axis).
    """
    raise NotImplementedError


# =============================================================================
# SECTION 8: LOW-ENERGY (DIRAC) PHYSICS
# =============================================================================
def fermi_velocity_numerical(t: float = T_HOP, a: float = A_LATTICE) -> float:
    """
    GOAL
        Extract the Fermi velocity near K numerically from the band slope
        (finite difference of E(k) at small |q| from K), returned in m/s.

    LEARN
        - Near K, E(q) ≈ ± hbar * v_F * |q|: a massless Dirac fermion.
        - Unit conversion: eV*Angstrom / hbar -> m/s.

    HINTS
        - Sample several small q in different directions to check isotropy.
        - Compare with the analytic result in terms of t and a (in the references).
          You should land near 1e6 m/s.

    VALIDATE
        - Within ~1% of the analytic formula for small q
        - Same value for any direction of q (isotropic near K)
    """
    raise NotImplementedError


def dos_low_energy_check(energy_axis: np.ndarray, dos: np.ndarray) -> None:
    """
    GOAL
        Fit the DOS at small |E| and compare against the analytic linear-in-|E|
        form from the Dirac dispersion. Print the fitted vs. analytic slope.
    """
    raise NotImplementedError


# =============================================================================
# SECTION 9: PLANNING AHEAD FOR TWISTED/STACKED SYSTEMS (design exercises)
# =============================================================================
# These are not implementation tasks yet. Discuss as a team before extending.
#
#  1. Which functions above assume exactly 2 orbitals? Rewrite signatures so the
#     Hamiltonian size is a parameter (bilayer AB: 4x4; twisted bilayer
#     continuum model: hundreds of plane-wave states).
#  2. In twisted bilayer graphene, the moire period is ~ a / (2 sin(theta/2)).
#     What is it at 1.1 degrees? Why does that make real-space tight-binding
#     expensive and why do papers use the Bistritzer-MacDonald continuum model?
#  3. How would you add interlayer hopping to build_hamiltonian for AB-stacked
#     bilayer graphene? What new parameters appear (gamma_1, etc.)?
#  4. For superconductivity, what extra ingredients are needed beyond band
#     structure? (Look up: Bogoliubov-de Gennes Hamiltonian, mean-field gap
#     equation, flat bands and DOS at the Fermi level, Cooper pairing.)
#  5. Which of your validation checks will still be valid for the bilayer?
#     Which will break (e.g., particle-hole symmetry, bandwidth = 6t)?


# =============================================================================
# MAIN: SUGGESTED ORDER OF WORK
# =============================================================================
def main() -> None:
    """
    Fill this in as sections get completed. Suggested order:

        1. Lattice            -> get_lattice_vectors, get_basis_positions,
                                 get_nearest_neighbor_vectors, plot_real_space_lattice
        2. Reciprocal space   -> get_reciprocal_vectors, get_high_symmetry_points,
                                 plot_brillouin_zone
        3. Hamiltonian        -> build_hamiltonian, check_hamiltonian
        4. Bands              -> make_k_path, compute_bands, plot_band_structure,
                                 plot_band_surface_3d
        5. Sampling + DOS     -> make_k_grid, compute_dos, plot_dos
        6. Dirac physics      -> fermi_velocity_numerical, dos_low_energy_check
        7. Discussion         -> Section 8 design exercises

    Sections 1-2 can be done in parallel with Section 6's reading.
    Sections 4 and 5 can be split between sub-teams once Section 3 passes its checks.
    """
    lattice_vecs = get_lattice_vectors(A_LATTICE)
    reciprocal_vecs = get_reciprocal_vectors(lattice_vecs)
    hsp = get_high_symmetry_points(reciprocal_vecs)

    while True:
        print("[0] - Real space + Reciprocal space")
        print("[1] - Nearly Free Electron Model")
        print("[2] - Tight-Binding Model")

        model_input = input("")

        if model_input not in ("0", "1", "2"):
            print("Invalid option")
        else:
            while model_input == "0":
                n_input = int(input("How many n x n hexagons:\n"))

                create_lattice_plots("Lattice Plots", n_input)

                plt.show()
            while model_input == "1":
                print("[3] - Hamiltonian with 3 terms")
                print("[7] - Hamiltonian with 7 terms")

                term_input = input("")

                if term_input not in ("3", "7"):
                    print("Invalid option")
                else:
                    if term_input == "3":
                        create_plots("NFE Model with 3 terms", NFE_build_hamiltonian_3_terms, hsp, ["Gamma", "K", "M", "Gamma"])
                    elif term_input == "7":
                        create_plots("NFE Model with 7 terms", NFE_build_hamiltonian_7_terms, hsp, ["Gamma", "K", "M", "Gamma"])
                        
                plt.show()

                

if __name__ == "__main__":
    main()
