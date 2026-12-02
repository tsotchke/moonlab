# Visualization API

Moonlab provides ASCII, SVG, and LaTeX diagram renderers for quantum circuits in [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) and Feynman diagrams in [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h). Both modules are compiled into the library when the visualization build option is enabled in [CMakeLists.txt](../../CMakeLists.txt) and are tested by [`tests/unit/test_circuit_diagram.c`](../../tests/unit/test_circuit_diagram.c) and [`tests/unit/test_feynman.c`](../../tests/unit/test_feynman.c).

## Symbol Visibility Note

In [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h), 10 core lifecycle and gate-insertion functions carry `MOONLAB_API`, whereas rendering, option, and utility functions do not carry `MOONLAB_API` and are hidden if built with hidden symbol visibility enabled. Similarly, in [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h), 12 core lifecycle, standard-process, and ASCII-render declarations carry `MOONLAB_API`, whereas SVG, LaTeX, one-loop presets, and additional propagator helpers omit `MOONLAB_API`.

---

## Quantum Circuit Diagram Renderer

Guarded by `CIRCUIT_DIAGRAM_H` in [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) and implemented in [`src/visualization/circuit_diagram.c`](../../src/visualization/circuit_diagram.c), the circuit renderer constructs time-slotted quantum and classical wire diagrams up to the static bounds below.

### Constants and Element Types

| Symbol | Kind | Meaning | Header |
|---|---|---|---|
| `CIRCUIT_DIAGRAM_H` | Macro | Header include guard | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |
| `CIRCUIT_MAX_QUBITS` | Macro | Maximum quantum wires (32) | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |
| `CIRCUIT_MAX_CLASSICAL` | Macro | Maximum classical bits (32) | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |
| `CIRCUIT_MAX_ELEMENTS` | Macro | Maximum circuit elements (1024) | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |
| `CIRCUIT_MAX_LABEL_LEN` | Macro | Maximum gate or qubit label length (32) | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |
| `CIRCUIT_MAX_TITLE_LEN` | Macro | Maximum diagram title length (128) | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |
| `CIRCUIT_GATE_SINGLE` | Enum constant | Single-qubit gate in `circuit_element_type_t` | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |
| `CIRCUIT_GATE_CONTROLLED` | Enum constant | Controlled two-qubit gate in `circuit_element_type_t` | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |
| `CIRCUIT_GATE_MULTI` | Enum constant | Multi-qubit gate (SWAP, Toffoli, Fredkin) in `circuit_element_type_t` | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |
| `CIRCUIT_MEASUREMENT` | Enum constant | Projective measurement in `circuit_element_type_t` | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |
| `CIRCUIT_BARRIER` | Enum constant | Visual barrier separator in `circuit_element_type_t` | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |
| `CIRCUIT_RESET` | Enum constant | Qubit reset to zero state in `circuit_element_type_t` | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |
| `CIRCUIT_LABEL` | Enum constant | Custom wire annotation in `circuit_element_type_t` | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |

| Typedef Name | Kind | Purpose | Header |
|---|---|---|---|
| `circuit_element_type_t` | Typedef enum | Kind tag for circuit diagram elements | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |
| `circuit_element_t` | Typedef struct | Gate, measurement, barrier, or reset slot descriptor | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |
| `circuit_diagram_t` | Typedef struct | Circuit diagram container with qubit and classical wires | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |
| `render_options_t` | Typedef struct | Width, height, spacing, color, font, and SVG canvas options | [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) |

### Circuit Construction and Export API

The functions in [`src/visualization/circuit_diagram.h`](../../src/visualization/circuit_diagram.h) build diagrams and export ASCII, SVG, and LaTeX quantikz representations:

- `circuit_create`, `circuit_create_with_classical`, `circuit_free`, `circuit_set_title`, `circuit_set_qubit_label`, `circuit_get_depth`, and `circuit_clear` manage diagram allocation, metadata, and reset.
- `circuit_add_gate`, `circuit_add_rotation`, `circuit_add_controlled`, `circuit_add_controlled_rotation`, `circuit_add_toffoli`, `circuit_add_fredkin`, `circuit_add_swap`, `circuit_add_measurement`, `circuit_add_barrier`, `circuit_add_barrier_all`, and `circuit_add_reset` append circuit elements and advance per-qubit time slots.
- `circuit_default_options`, `circuit_compact_options`, and `circuit_publication_options` return preset layout configurations.
- `circuit_render_ascii`, `circuit_print_ascii`, `circuit_print_ascii_opts`, `circuit_render_svg`, `circuit_save_svg`, `circuit_render_latex`, and `circuit_save_latex` render and write diagram output.
- `circuit_get_element_at`, `circuit_format_angle`, and `circuit_from_string` inspect slots, format angles as pi fractions, and parse semicolon-delimited gate strings.

```c
MOONLAB_API circuit_diagram_t *circuit_create(int num_qubits);
MOONLAB_API circuit_diagram_t *circuit_create_with_classical(int num_qubits, int num_classical);
MOONLAB_API void circuit_free(circuit_diagram_t *circuit);
MOONLAB_API void circuit_set_title(circuit_diagram_t *circuit, const char *title);
void circuit_set_qubit_label(circuit_diagram_t *circuit, int qubit, const char *label);
MOONLAB_API int circuit_get_depth(const circuit_diagram_t *circuit);
void circuit_clear(circuit_diagram_t *circuit);

MOONLAB_API int circuit_add_gate(circuit_diagram_t *circuit, int qubit, const char *name);
int circuit_add_rotation(circuit_diagram_t *circuit, int qubit, const char *name, double angle);
MOONLAB_API int circuit_add_controlled(circuit_diagram_t *circuit, int control, int target, const char *name);
int circuit_add_controlled_rotation(circuit_diagram_t *circuit, int control, int target,
                                    const char *name, double angle);
MOONLAB_API int circuit_add_toffoli(circuit_diagram_t *circuit, int ctrl1, int ctrl2, int target);
int circuit_add_fredkin(circuit_diagram_t *circuit, int control, int target1, int target2);
MOONLAB_API int circuit_add_swap(circuit_diagram_t *circuit, int qubit1, int qubit2);
MOONLAB_API int circuit_add_measurement(circuit_diagram_t *circuit, int qubit, int classical_bit);
int circuit_add_barrier(circuit_diagram_t *circuit, const int *qubits, int num_qubits);
int circuit_add_barrier_all(circuit_diagram_t *circuit);
int circuit_add_reset(circuit_diagram_t *circuit, int qubit);

render_options_t circuit_default_options(void);
render_options_t circuit_compact_options(void);
render_options_t circuit_publication_options(void);

char *circuit_render_ascii(const circuit_diagram_t *circuit, const render_options_t *opts);
void circuit_print_ascii(const circuit_diagram_t *circuit);
void circuit_print_ascii_opts(const circuit_diagram_t *circuit, const render_options_t *opts);
char *circuit_render_svg(const circuit_diagram_t *circuit, const render_options_t *opts);
int circuit_save_svg(const circuit_diagram_t *circuit, const char *filename, const render_options_t *opts);
char *circuit_render_latex(const circuit_diagram_t *circuit);
int circuit_save_latex(const circuit_diagram_t *circuit, const char *filename);

const circuit_element_t *circuit_get_element_at(const circuit_diagram_t *circuit, int qubit, int time);
char *circuit_format_angle(double angle, char *buffer, size_t buffer_size);
circuit_diagram_t *circuit_from_string(int num_qubits, const char *gate_string);
```

---

## Feynman Diagram Renderer

Guarded by `FEYNMAN_DIAGRAM_H` in [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) and implemented in [`src/visualization/feynman_diagram.c`](../../src/visualization/feynman_diagram.c), the Feynman renderer creates vertex-and-propagator graphs for QFT processes and renders them to ASCII, SVG, or TikZ-Feynman LaTeX.

### Constants, Particle Types, and Structs

| Symbol | Kind | Meaning | Header |
|---|---|---|---|
| `FEYNMAN_DIAGRAM_H` | Macro | Header include guard | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `FEYNMAN_MAX_VERTICES` | Macro | Maximum vertices per diagram (64) | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `FEYNMAN_MAX_PROPAGATORS` | Macro | Maximum propagators per diagram (128) | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `FEYNMAN_MAX_LABEL_LEN` | Macro | Maximum vertex or propagator label length (32) | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `FEYNMAN_MAX_TITLE_LEN` | Macro | Maximum title or process notation length (128) | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `PARTICLE_FERMION` | Enum constant | Forward-arrow fermion line in `particle_type_t` | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `PARTICLE_ANTIFERMION` | Enum constant | Backward-arrow antifermion line in `particle_type_t` | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `PARTICLE_PHOTON` | Enum constant | Wavy electromagnetic propagator in `particle_type_t` | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `PARTICLE_GLUON` | Enum constant | Curly QCD gluon propagator in `particle_type_t` | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `PARTICLE_W_BOSON` | Enum constant | Dashed charged weak boson in `particle_type_t` | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `PARTICLE_Z_BOSON` | Enum constant | Dashed neutral weak boson in `particle_type_t` | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `PARTICLE_HIGGS` | Enum constant | Dotted Higgs boson line in `particle_type_t` | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `PARTICLE_SCALAR` | Enum constant | Dashed scalar field propagator in `particle_type_t` | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `PARTICLE_GHOST` | Enum constant | Faddeev-Popov ghost line in `particle_type_t` | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `PARTICLE_GRAVITON` | Enum constant | Graviton line in `particle_type_t` | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |

| Typedef Name | Kind | Purpose | Header |
|---|---|---|---|
| `particle_type_t` | Typedef enum | Propagator line-style selector | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `feynman_vertex_t` | Typedef struct | Interaction or external vertex coordinates and label | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `feynman_propagator_t` | Typedef struct | Directed propagator edge with particle type and momentum | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `feynman_diagram_t` | Typedef struct | Complete diagram with vertices, propagators, and bounding box | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |
| `feynman_options_t` | Typedef struct | Dimensions, label, vertex, wave, and font rendering options | [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) |

### Feynman Construction, Presets, and Rendering API

The functions declared in [`src/visualization/feynman_diagram.h`](../../src/visualization/feynman_diagram.h) assemble vertices, edges, and standard QED topologies:

- `feynman_create`, `feynman_free`, `feynman_set_title`, and `feynman_set_loop_order` manage diagram lifecycle, title text, and loop order metadata.
- `feynman_add_vertex`, `feynman_add_vertex_labeled`, and `feynman_add_external_vertex` place interaction and external vertices in diagram coordinates.
- `feynman_add_fermion`, `feynman_add_antifermion`, `feynman_add_photon`, `feynman_add_gluon`, `feynman_add_w_boson`, `feynman_add_z_boson`, `feynman_add_higgs`, `feynman_add_scalar`, `feynman_add_propagator`, `feynman_add_incoming`, and `feynman_add_outgoing` connect internal propagators and external particle lines.
- `feynman_create_qed_vertex`, `feynman_create_ee_to_mumu`, `feynman_create_compton`, `feynman_create_pair_annihilation`, `feynman_create_electron_self_energy`, `feynman_create_vacuum_polarization`, `feynman_create_moller_scattering`, and `feynman_create_bhabha_scattering` build standard tree-level and one-loop diagrams.
- `feynman_default_options`, `feynman_publication_options`, `feynman_render_ascii`, `feynman_print_ascii`, `feynman_render_svg`, `feynman_save_svg`, `feynman_render_latex`, `feynman_save_latex`, `feynman_get_vertex`, `feynman_update_bounds`, `feynman_particle_type_name`, and `feynman_tikz_style` configure, query, and render diagrams.

```c
MOONLAB_API feynman_diagram_t *feynman_create(const char *process);
MOONLAB_API void feynman_free(feynman_diagram_t *diagram);
MOONLAB_API void feynman_set_title(feynman_diagram_t *diagram, const char *title);
MOONLAB_API void feynman_set_loop_order(feynman_diagram_t *diagram, int order);

MOONLAB_API int feynman_add_vertex(feynman_diagram_t *diagram, double x, double y);
int feynman_add_vertex_labeled(feynman_diagram_t *diagram, double x, double y, const char *label);
int feynman_add_external_vertex(feynman_diagram_t *diagram, double x, double y, const char *label);

MOONLAB_API int feynman_add_fermion(feynman_diagram_t *diagram, int from, int to, const char *label);
int feynman_add_antifermion(feynman_diagram_t *diagram, int from, int to, const char *label);
MOONLAB_API int feynman_add_photon(feynman_diagram_t *diagram, int from, int to, const char *label);
int feynman_add_gluon(feynman_diagram_t *diagram, int from, int to, const char *label);
int feynman_add_w_boson(feynman_diagram_t *diagram, int from, int to, const char *label);
int feynman_add_z_boson(feynman_diagram_t *diagram, int from, int to, const char *label);
int feynman_add_higgs(feynman_diagram_t *diagram, int from, int to, const char *label);
int feynman_add_scalar(feynman_diagram_t *diagram, int from, int to, const char *label);
int feynman_add_propagator(feynman_diagram_t *diagram, int from, int to,
                           particle_type_t type, const char *label);
int feynman_add_incoming(feynman_diagram_t *diagram, int vertex, particle_type_t type,
                         const char *label, double direction);
int feynman_add_outgoing(feynman_diagram_t *diagram, int vertex, particle_type_t type,
                         const char *label, double direction);

MOONLAB_API feynman_diagram_t *feynman_create_qed_vertex(void);
MOONLAB_API feynman_diagram_t *feynman_create_ee_to_mumu(void);
MOONLAB_API feynman_diagram_t *feynman_create_compton(void);
MOONLAB_API feynman_diagram_t *feynman_create_pair_annihilation(void);
feynman_diagram_t *feynman_create_electron_self_energy(void);
feynman_diagram_t *feynman_create_vacuum_polarization(void);
feynman_diagram_t *feynman_create_moller_scattering(void);
feynman_diagram_t *feynman_create_bhabha_scattering(void);

feynman_options_t feynman_default_options(void);
feynman_options_t feynman_publication_options(void);
MOONLAB_API char *feynman_render_ascii(const feynman_diagram_t *diagram, const feynman_options_t *opts);
void feynman_print_ascii(const feynman_diagram_t *diagram);
char *feynman_render_svg(const feynman_diagram_t *diagram, int width, int height);
int feynman_save_svg(const feynman_diagram_t *diagram, const char *filename, int width, int height);
char *feynman_render_latex(const feynman_diagram_t *diagram);
int feynman_save_latex(const feynman_diagram_t *diagram, const char *filename);
const feynman_vertex_t *feynman_get_vertex(const feynman_diagram_t *diagram, int id);
void feynman_update_bounds(feynman_diagram_t *diagram);
const char *feynman_particle_type_name(particle_type_t type);
const char *feynman_tikz_style(particle_type_t type);
```
