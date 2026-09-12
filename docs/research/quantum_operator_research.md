# Quantum operator learning for higher-dimensional PDEs

## 1. Assessment

Quantum operator learning is a scientifically credible research direction with substantial unresolved problems. It already includes Fourier architectures, DeepONet variants, quantum spectral coefficient prediction, continuous-variable constructions, and quantum-assisted statistical modelling. A new project cannot establish its originality merely by combining quantum circuits with an operator network or applying that combination to a three-dimensional PDE.

The strongest opportunity relevant to accurate field generation is more specific. Develop a conditional quantum operator whose representation, measurement procedure and field reconstruction are designed together, and determine whether its total cost remains competitive as spatial dimension, resolution and solution complexity increase. This is an open research objective, not an established advantage or a certified novel architecture.

The literature supports three different kinds of achievement that should not be conflated.

- A quantum model can be an effective, compact function approximator.
- A quantum algorithm can have favourable asymptotic complexity under stated access, conditioning and accuracy assumptions.
- A complete quantum-assisted computation can outperform an appropriate classical computation on the same scientific task.

Evidence for the first two is appreciably stronger than evidence for the third in general-purpose classical PDE operator learning. Parameter-efficient quantum neural operators and conditional quantum PDE algorithms are real results. They do not establish that an accurate full-field surrogate will become inexpensive simply because its latent state fits into a small quantum register.

Three candidate research gaps merit consideration, in this order for a project that retains field generation as its primary output.

| Priority | Candidate gap | Potential scientific contribution | Principal risk |
| --- | --- | --- | --- |
| 1 | Field reconstruction with controlled measurement cost across resolutions | A quantum operator with an explicit relationship between physical error, representation size and quantum resources | The required representation size or measurement count grows as rapidly as the classical problem |
| 2 | Identifying physical operator families that benefit from quantum representations | A theory and experimental characterization linking PDE structure to trainability, approximation and classical simulability | The apparent benefit is reproduced by a classical tensor or Fourier model |
| 3 | Condition-dependent prediction of selected physical observables | A useful learned quantum computation for genuinely high-dimensional dynamics | The task no longer produces a full field, or direct classical estimation is cheaper |

The third has the clearest connection to some rigorous quantum algorithmic results. The first is the closest match to a research programme on accurate multidimensional solution fields. These priorities are analytical judgments, not rankings established by the cited papers.

## 2. What higher dimension means

Let a PDE have spatial or configuration-space dimension \(d\), with \(n\) discretisation points in each coordinate. Its tensor-product grid has

\[
N=n^d
\]

values per scalar field at one time. Physical dimension, grid resolution, parameter-vector dimension and neural latent dimension are different quantities.

A three-dimensional spatial simulation can have an enormous \(N\) while \(d=3\). A kinetic equation with three position and three velocity coordinates has \(d=6\). A two-dimensional PDE with hundreds of uncertain coefficients still has two spatial coordinates. A network with a 256-dimensional latent representation need not solve a PDE with more than one spatial coordinate.

Amplitude encoding can represent a normalised \(N\)-component vector using approximately

\[
q=\lceil\log_2 N\rceil
\]

qubits, excluding auxiliary registers. This is a statement about quantum-state representation. It is not a statement that arbitrary input loading, evolution, training or classical output requires only \(q\) operations.

The desired output determines which scaling claims are meaningful.

| Output | Scientific use | Computational implication |
| --- | --- | --- |
| All field values on a classical grid | Field visualisation, downstream numerical processing and spatial error assessment | Writing \(N\) values already requires at least order-\(N\) output work |
| A compact representation evaluated at selected coordinates | Local field values, detector traces or adaptive reconstruction | Representation construction and each evaluation must be counted |
| A few physical observables | Flux, energy, moments, reaction rates or response statistics | Avoids full-field output, but answers a narrower question |
| A coherent quantum state | Subsequent quantum computation | Quantum-state error does not by itself describe the accuracy or cost of a classical field |

The output-size argument does not prohibit every full-field quantum speedup. It prohibits attributing an end-to-end logarithmic full-output cost to logarithmic register size. A polynomial or practical advantage could still exist if the competing classical computation costs substantially more than writing the output. Input and output requirements have long been central to assessing quantum numerical algorithms. [Aaronson, 2015](https://www.scottaaronson.com/papers/qml.pdf).[^1]

## 3. The closest quantum operator literature

### Established operator architectures

| Work | Mechanism and actual evidence | Relevance to the proposed research |
| --- | --- | --- |
| Quantum Fourier Networks, 2024 | Quantum implementations of Fourier operator components, with unary representations and classical numerical experiments on Burgers, Darcy and Navier–Stokes problems | Quantum spectral operator learning is established. Its resource model must be distinguished from binary amplitude encoding |
| Quantum DeepONet, 2025 | Classically trained orthogonal branch and trunk networks, with quantum layer evaluation and tomography. The analysed inference dependence includes measurement precision | A theoretical layer-level benefit is not a demonstrated large-field hardware benefit |
| QuanONet, ICML 2025 and a 2026 journal extension | Input functions and output coordinates enter quantum circuit blocks. The extension develops an implicit quadratic feature representation and matched-parameter experiments | A small circuit can be an expressive operator model, but latent-dimension scaling is not spatial-dimension scaling |
| Partitioned Hybrid QFNO, 2025 | Partitions spectral computation between quantum and classical components and evaluates it with quantum simulation | Partitioning quantum Fourier computation is already explored |
| Quantum AS-DeepONet, 2026 preprint | Parameterised circuits combined with cross-subnetwork attention for two-spatial-dimensional evolution equations | Two-dimensional quantum operator learning is not an untouched application |
| Continuous-Variable QFNO, 2026 | Photonic Gaussian operations represent Fourier processing. Classical simulations include cross-resolution evaluation | Neither resolution transfer nor photonic Fourier processing alone establishes originality |
| HQ-LP-FNO, 2026 preprint | A mode-shared quantum mixer within a classical 3D FNO for laser-processing fields, including a matched classical mixer | A quantum module in a genuine 3D physical surrogate already exists |
| NVQLS, 2026 preprint | A classical network maps PDE inputs to circuit angles representing spectral coefficients, trained through a weak-form objective | Conditional circuit generation and unsupervised quantum spectral operator learning are already proposed |
| Quantum SEDONet, August 2026 preprint | Boundary-matched Fourier and Chebyshev coordinate embeddings within Quantum DeepONet | Adding spectral features appropriate to boundary conditions is already explored |

Primary sources are [Quantum Fourier Networks](https://arxiv.org/abs/2306.15415), [Quantum DeepONet](https://arxiv.org/html/2409.15683v2), [QuanONet at ICML](https://openreview.net/pdf?id=gedP1zQzX4), [the QuanONet journal extension](https://www.nature.com/articles/s42256-026-01289-7), [PH-QFNO](https://arxiv.org/abs/2507.08746), [Quantum AS-DeepONet](https://arxiv.org/html/2603.02261v1), [CV-QFNO](https://www.preprints.org/manuscript/202605.1199), [HQ-LP-FNO](https://arxiv.org/html/2604.04828v1), [NVQLS](https://arxiv.org/html/2605.27408v1), and [Quantum SEDONet](https://arxiv.org/abs/2608.27626).[^2][^3][^4][^5][^6][^7][^8][^9][^10][^11]

### Details that change the interpretation

Quantum DeepONet uses unary encoding. A layer uses a number of qubits proportional to its width, not the logarithm of its width. Its orthogonal transformation has an explicit classical counterpart, and ideal quantum and classical evaluations agree. The analysis includes an \(O(n/\delta^2)\) dependence for inference at measurement precision \(\delta\). This supports studying a particular quantum implementation of an operator model, not assuming exponentially reduced resources for an arbitrary classical field. See Sections 2.1 and 2.4 of [Quantum DeepONet](https://arxiv.org/html/2409.15683v2).

The 2026 QuanONet extension reports scaling to latent dimension \(p=256\). The [official scaling script](https://github.com/Wang-Ruocheng/QuanONet/blob/main/scripts/reproduce_scaling.sh) uses an antiderivative problem and maps that latent dimension to eight qubits. This is useful representational evidence, not a demonstration of 256-coordinate PDEs. The new journal paper's complete proofs were not accessible for independent examination. Its published abstract and official implementation support the narrower interpretation used here.

HQ-LP-FNO is a particularly useful control on enthusiasm about quantum parameter savings. Its parameter-matched classical mixer achieves better reported relative temperature errors and liquid-fraction overlap than the tested quantum mixer in Table 4. Appendix B estimates approximately 90,000 distinct circuit evaluations for one forward pass. Noise testing concerns an isolated mixer rather than a complete measured field calculation. These results do not invalidate quantum mixers, but they show why a reduction in weights can coexist with a large execution burden. See [Sections III–IV and Appendix B](https://arxiv.org/html/2604.04828v1).

NVQLS reports conditional per-iteration complexity under efficient state-preparation assumptions. Its classical comparison assumes dense mappings with \(O(N^2)\) parameter growth, not the best available tensor or implicit operator model. Its two-dimensional experiments use eight basis functions per coordinate and six qubits. Table 8 reports 24–208 hours of classical GPU simulation for those cases. Those timings are not quantum hardware estimates, but they show that a small circuit does not guarantee a small research-compute budget. See [Appendices C, E and Table 8](https://arxiv.org/html/2605.27408v1).

CV-QFNO explicitly distinguishes its classical implementation from quantum acceleration and already demonstrates resolution transfer. The narrower unresolved issue is whether a physically specified quantum implementation retains an advantageous total cost at controlled field error as grids and registers change. See [Sections 2.3–2.4 and 3](https://www.preprints.org/manuscript/202605.1199).

### Adjacent methods that constrain novelty

Quantum resources used only during training are not a new concept. Shadow models establish a general framework for classical inference after quantum learning. A 2026 cloud-cover study also examines classical shadow representations, finite sampling and physical-model integration. Any similar proposal must compare with the same classical surrogate trained directly on the original data. [Shadows of quantum machine learning](https://www.nature.com/articles/s41467-024-49877-8), [cloud-cover shadow models](https://arxiv.org/html/2608.20076v1).[^12][^13]

Quantum-informed modelling of spatiotemporal chaos combines an offline quantum statistical model with a classical predictor. The complete method generates trajectories from initial states and reports short-horizon field errors as well as long-horizon statistics. Its latest manuscript includes a high-capacity classical variational-autoencoder comparison trained on the same data. The channel-flow hardware experiment learns two-dimensional cross-sectional statistics for use in a classical three-dimensional simulation. This is relevant evidence for quantum-assisted physical modelling, but not a quantum operator replacing the complete three-dimensional evolution. [Quantum-informed modelling, version 5](https://arxiv.org/html/2507.19861v5).[^14]

The follow-up gives a measurement separation for post-hoc Pauli-expectation magnitudes against adaptive single-copy quantum-state access. That comparator is not an unrestricted classical learner with the original physical data. Its weather experiment also includes a classical covariance control reproducing the regularisation benefit, although under a reduced training budget. Compact representation, improved trajectory statistics and this measurement separation are distinct contributions. [Follow-up analysis, version 4](https://arxiv.org/html/2606.13422v4).[^15]

Photonic neural fields already jointly train phase encoding, interference and measurement-based reconstruction for PDE residual minimisation. The experiments are instance-specific rather than a demonstrated operator across a family of initial conditions. The authors explicitly identify operator-learning extensions and physical execution as further work. Consequently, trainable photonic measurement is relevant prior art, not an original ingredient available to claim without qualification. [Photonic neural fields](https://arxiv.org/html/2606.18713v1).[^16]

## 4. What quantum PDE algorithms establish

### Linear transformations and quantum evolution

Schrödingerisation embeds suitable linear dynamics into a larger Hamiltonian system by introducing an auxiliary coordinate. Its quantum complexity depends on generator structure and magnitude, evolution time, state preparation and solution-norm factors. It is not itself a neural operator trained across inputs. Furthermore, a classical neural architecture inspired by this transformation already exists. Simply learning a Schrödingerised propagator would therefore require a much more precise novelty argument. [Jin, Liu and Yu, PRL 2024](https://ins.sjtu.edu.cn/people/shijin/PS/PhysRevLett-JinLiuYu.pdf), [SKNO](https://arxiv.org/abs/2505.11766).[^17][^18]

Linearity must be distinguished at two levels. A PDE can be linear in its evolving field while its solution depends nonlinearly on coefficients or geometry. A conditional model can therefore be nonlinear in those classical inputs while representing linear propagation of the field. Conversely, a unitary circuit acting on an amplitude-encoded unknown state does not automatically implement arbitrary nonlinear PDE evolution.

### Nonlinear dissipative equations

Carleman methods embed polynomial nonlinear dynamics into larger linear systems. The reaction–diffusion analysis of An and collaborators uses a maximum principle to obtain a useful convergence condition. Nevertheless, the runtime retains discretisation, truncation and state-extraction factors. Their numerical illustrations do not establish large-dimensional hardware execution. [Reaction–diffusion analysis](https://arxiv.org/pdf/2205.01141).[^19]

Later work improves rescaling and integration, but explicitly identifies a tension between maximum-norm PDE stability and the two-norm condition needed by the rescaled quantum algorithm. Grid refinement can still constrain the efficient regime. General nonlinear algorithms also have worst-case limitations associated with amplification and distinguishability. These are reasons to specify a stable equation family, not reasons to declare all nonlinear quantum PDE computation impossible. [Costa and collaborators, 2025](https://www.nature.com/articles/s41534-025-01084-z), [Liu and collaborators, PNAS](https://arxiv.org/pdf/2011.03185), [limitations and fast-forwarding](https://arxiv.org/pdf/2211.05246).[^20][^21][^22]

### Fluid dynamics

An end-to-end analysis by Jennings and collaborators finds a more restricted opportunity than a simple exponential fluid-simulation speedup. It includes convergence, conditioning, time stepping and readout in a Carleman lattice-Boltzmann construction. Memory compression and runtime savings have different scaling, and the useful regime is conditional. This makes turbulent 3D Navier–Stokes a demanding validation target, not the cleanest first problem for establishing a new quantum-learning principle. [End-to-end fluid analysis](https://arxiv.org/pdf/2512.03758).[^23]

### Genuinely high-dimensional Fokker–Planck dynamics

Kharazi and collaborators derive favourable complexity for reaction-rate estimation in interacting-particle Fokker–Planck dynamics. Their construction avoids preparing the entire dissipatively evolved field. Important assumptions concern potential regularity, reactant/product state preparation and the accuracy convention. Relative accuracy can restore dependence on a small rate. The comparison is between analytical guarantees, not a proof that every practical classical estimator is slower. [Full paper](https://arxiv.org/html/2601.15523v2).[^24]

This is positive evidence for a physically meaningful high-dimensional quantum task. It is not evidence that the same algorithm cheaply outputs the full probability density. A research programme based on such observables should state that scope explicitly.

Reuse also requires careful attribution. Quantum uncertainty-quantification algorithms already combine many inputs through parameter lifting and transformed evolution. Learning a response family remains distinct from this procedure, but merely reusing a propagator is not sufficient methodological novelty. [Quantum uncertainty quantification](https://arxiv.org/pdf/2209.11220).[^25]

These complexity results assume access to coherent state preparation, controlled evolution and other specified quantum subroutines. They should be distinguished from executing a shallow variational circuit on current noisy hardware. A fault-tolerant resource estimate is not a near-term hardware benchmark.

## 5. The important unresolved costs

### Input representation

A circuit that receives a compact physical parameter vector has a different loading problem from one that receives an arbitrary field sampled at millions of points. Both are valid tasks. They should not be compared as if they had the same input information.

For sampled initial conditions or coefficients, a resolution-consistent encoder could approximate functionals such as integrals against basis functions, or aggregate coordinate-value samples with appropriate quadrature weights. Its approximation error and classical work belong in the total cost. Calling the result a quantum embedding does not remove the classical preprocessing.

### Representation size

The number of trainable gates, number of qubits, state-vector dimension and number of independently useful features are not interchangeable. A circuit with a small parameter vector describes a restricted family of states. An exponentially large ambient space alone does not prove that the states needed by a PDE family can be represented and learned efficiently.

Classical tensor methods are especially important here. MG-TFNO reduces both parameter storage and spatial processing requirements. SepONet separates coordinate processing for operator learning. Neither establishes a universal escape from dimensionality, but both invalidate treating a dense full-grid network as the only classical alternative. [MG-TFNO](https://arxiv.org/abs/2310.00120), [SepONet](https://arxiv.org/html/2407.11253v3).[^26][^27]

### Measurement and physical accuracy

A normalised amplitude state does not directly supply the field norm, signed values or phase relative to a physical reference. Suitable interference measurements, auxiliary information or classical decoders can address these requirements. Their accuracy and cost must be included.

For ordinary independent-shot estimates, variance decreases with the number of repetitions. A field reconstructed from many noisy estimates can accumulate or amplify these errors. This is not a universal inverse-square lower bound for every quantum algorithm. Coherent amplitude-estimation procedures have different requirements and precision dependence.

An \(L^2\)-accurate field can still have inaccurate derivatives or weak components. Low amplitude, high frequency and small spatial scale are distinct properties. A quantum representation does not automatically resolve any of them.

### Trainability and classical simulation

Many known constructions that avoid barren plateaus have structure that can also facilitate classical simulation. This is not a theorem that every trainable quantum model is classically efficient. The literature contains counterexamples under specified assumptions. The relevant question is whether the trained PDE model is both useful and expensive to reproduce classically. [Absence of barren plateaus and simulability](https://arxiv.org/html/2312.09121v3), [trainability and dequantisation](https://arxiv.org/html/2406.07072v3).[^28][^29]

Learning changes the comparison further. Classical training data can make a prediction problem easier than computing the underlying process from first principles. A hard-to-simulate circuit does not therefore establish an advantage over a trained classical surrogate. [Power of data in quantum machine learning](https://www.nature.com/articles/s41467-021-22539-9).[^30]

## 6. Candidate gap one

### Quantum operators with field-level error and measurement budgets

The research question is whether one conditional model can generate accurate fields across parameter configurations and discretisations while keeping measurement demand tied to the information needed for the solution, rather than automatically executing a circuit for every output point or retained spectral mode.

A concrete starting representation is

\[
\widehat u_\theta(a,t,x)
=\sum_{j=1}^{r}\widehat c_{\theta,j}(a,t)\,\phi_j(x).
\]

Here \(a\) contains the PDE coefficients and initial conditions. The predicted expansion coefficients are obtained from a condition-dependent quantum computation, and the decoder maps them into a physical field. Complex coefficients can be represented through paired real outputs with a defined physical phase convention. A separate scale can be included in the coefficients when a normalised state is used internally.

Inference receives only the specified PDE inputs and time. It does not require a numerical prior, a new numerical evolution, or per-instance optimisation. Offline training data, analytical basis functions and physics-based training losses remain compatible with this requirement.

This equation is not a novelty claim. Coefficient prediction, branch/trunk decompositions and classical decoding already have close precedents. The potentially valuable contribution is an architecture and analysis in which physical reconstruction error determines the encoding, observable selection, representation size and measurement allocation.

The simplest mathematical diagnostic is already informative. Suppose coefficient estimates are unbiased, with covariance \(\Sigma=\mathbb E[(\widehat c-c)(\widehat c-c)^\dagger]\), and the linear decoder is fixed during measurement. For the Gram matrix

\[
G_{ij}=\langle\phi_i,\phi_j\rangle_{\mathcal H}
\]

in the chosen physical norm, the expected squared error due to coefficient noise is

\[
\mathbb E\left\|
\sum_j(\widehat c_j-c_j)\phi_j
\right\|_{\mathcal H}^2
=\operatorname{tr}(G\Sigma).
\]

This is a standard covariance identity, not a proposed new theorem. It gives a concrete design requirement. A decoder that is well conditioned in \(L^2\) can be poorly conditioned for gradients, fluxes or higher derivatives. Measurement precision should reflect the actual quantity being reconstructed. Hardware bias also matters. With mean coefficient error \(b\) and covariance centred about that mean, the contribution becomes \(\operatorname{tr}(G\Sigma)+b^\dagger G b\).

For example, in an orthonormal \(L^2\) decoder, \(r\) independent bounded-variance coefficient estimates with equal shot count \(s\) have total variance bounded by order \(r/s\). A sufficient worst-case budget for total variance at most \(\varepsilon^2\) is then order \(r^2/\varepsilon^2\) shots when coefficients are measured separately. This upper bound is not a necessary cost for every representation. Commuting groups and joint measurements can change the count. The example shows why a small circuit or a fixed decoder width is insufficient as a resource argument.

The new research would need to address four coupled questions.

1. Does the encoder converge when the same input function is sampled more finely?
2. How must \(r\), circuit depth and measurement settings grow as dimension and solution complexity increase?
3. Can the representation be chosen so that reconstruction is accurate without amplifying measurement noise excessively?
4. Does the complete computation beat the same encoder and decoder supplied by a classical coefficient model?

Rank is the principal danger. Families of translated fronts or moving discontinuities can require many terms in a fixed linear reconstruction. Nonlinear or transport-adapted decoders are relevant alternatives, but their evaluation and noise propagation must also be analysed. This limitation is already established in operator-learning work. [Nonlinear reconstruction](https://openreview.net/pdf?id=CrfhZAsJDsZ).[^31]

A meaningful success would be a derived and experimentally supported relationship between PDE regularity, representation complexity and quantum resources, together with competitive full-field accuracy. Adding a covariance penalty to an existing network without such evidence would be a much weaker contribution.

A meaningful failure would be that \(r\), the required precision, or the classical decoder grows until the purported advantage disappears. That outcome should be tested early.

## 7. Candidate gap two

### Physical structure that makes quantum representations useful

The literature still leaves a practically important selection problem. Which physical solution families expose useful interactions that a quantum model can learn economically, but that strong classical structured models do not reproduce equally well?

This should be investigated through controlled changes in the PDE, not only through larger circuit widths. Relevant variables include coefficient correlation length, anisotropy, contrast, wave number, interaction strength, and the number of independently varying input modes.

A concrete experiment would train comparable operator models on a family of multidimensional scattering or transport problems. Increase the difficulty systematically and record solution reconstruction rank, trained-circuit compressibility, finite-shot gradient signal and total error-cost curves. The goal is to identify a reproducible regime in which the quantum representation helps, together with regimes in which it does not.

Fourier support is not enough. Quantum models have structured Fourier representations, and their classical approximation depends on accessible coefficients, target alignment and sampling, not simply on the number of formal frequencies. Tensor-network descriptions provide another direct comparison with the learned circuit. [Fourier dequantisation analysis](https://arxiv.org/html/2309.11647v4), [tensor-network representation of quantum models](https://arxiv.org/abs/2307.06937).[^32][^33]

This gap is more foundational than candidate one. It could support an original model if the identified PDE structure motivates a specific circuit, rather than selecting a standard circuit and searching for a favourable benchmark afterwards.

The necessary classical controls are modest structured models, not an abandoned enormous dense FNO. They include the same encoder and decoder with a Fourier, bilinear or tensor coefficient map, and an efficient classical approximation of the actual trained quantum circuit.

The potential contribution is a physical criterion for quantum operator design. The main risk is that a classical representation reproduces the apparent advantage. That would reject a quantum-advantage claim, even if the resulting compact classical model remained useful.

## 8. Candidate gap three

### Learned observable operators for genuinely high-dimensional dynamics

For equations with many physical coordinates, returning selected observables is often the scientifically appropriate task. Examples include reaction rates in interacting-particle systems, integrated transport, energies and response statistics.

The candidate gap is not estimating such an observable once. It is learning its dependence on coefficients and initial conditions so that repeated evaluation is economical, with a complete accounting of quantum preparation, learning and measurement.

A generic formulation is

\[
(a,u_0,t)\longmapsto
\bigl(\mathcal J_1[u(t)],\ldots,\mathcal J_k[u(t)]\bigr).
\]

The outputs \(\mathcal J_j\) must be selected for physical reasons. An observable cannot justify the method merely because it is difficult to measure under a restricted quantum access model. A direct classical estimator receiving the original physical inputs remains an important competitor.

A promising study could use a structured interacting-particle Fokker–Planck family with varied potentials and initial distributions. It would compare a trained conditional quantum model with the relevant quantum algorithm, direct stochastic estimation, and classical operator regression. The recently developed reaction-rate algorithm supplies valuable prior art and a resource baseline, not evidence that a neural replacement is automatically better.

The advantage question is whether learning removes repeated expensive computation without reintroducing it through state preparation or training. An ensemble-averaged output must not be presented as an accurate individual trajectory.

This direction has a stronger connection to rigorous high-dimensional quantum algorithms than a generic 3D FNO replacement. However, it changes the primary scientific output from fields to observables. It should be pursued only as an explicit choice, not described as an equivalent solution to full-field generation.

## 9. Recommended PDE programme

For candidate one, the most coherent initial programme combines a phase-sensitive linear family with a controlled nonlinear extension.

| Role | PDE family | Why it is useful | What it does not establish |
| --- | --- | --- | --- |
| Initial diagnostic | Variable-coefficient elliptic equations in 2D and 3D | Tests input-function encoding, boundaries, coefficient contrast and resolution | Performance on smooth elliptic fields does not establish difficult wave dynamics |
| Main physical demonstration | Classical wave propagation in 2D and 3D | Tests oscillation, phase, scattering and interacting spatial directions | A restricted wave family does not establish general PDE performance |
| Nonlinear validation | Stable coupled reaction–diffusion dynamics | Tests whether the method generalises beyond linear field evolution | Results in a stable regime do not establish arbitrary nonlinear or turbulent dynamics |
| Alternative high-coordinate project | Structured kinetic or Fokker–Planck equations in 4D, 6D and beyond | Genuine coordinate growth and useful physical moments | Observable accuracy does not establish full-density reconstruction |

These are proposed experiments, not recommendations to build four complete projects simultaneously. Start with the diagnostic and main demonstration. Add the nonlinear family only if the representation and resource results justify it.

Linear Schrödinger dynamics would be an optional comparison closely aligned with quantum evolution. Success there should not replace evidence for the classical wave or transport problems that motivate this programme.

The wave family should include genuinely multidimensional structure. A product of one-dimensional analytic solutions is useful for checking implementation, but inadequate as the main evidence for difficult multidimensional representation. Similarly, a narrow fixed-frequency family should not support a general claim about oscillatory fields.

Kerr perturbations can remain a later application if desired, but they need not constrain the initial architecture. The primary decision should be the mathematical structure and required output of the PDE family.

## 10. A concrete first research study

The following is a proposed feasibility study, not a final architecture claimed to be original.

### Step one

Specify one input distribution, one output representation and one physical error norm. For a wave problem, retain the complex field or equivalent real components and evaluate phase-sensitive error. Distinguish prediction at selected points from construction of a complete field.

### Step two

Construct a conditional circuit whose inputs depend on the PDE configuration and time, with measurements reusable across many output coordinates. Couple it to a decoder that can be evaluated without another circuit call at each point. No numerical prior or per-instance training is used at inference. Compare linear spectral reconstruction with a suitable nonlinear decoder if translation or moving structure makes the linear rank large.

The research target is not measurement reuse by itself. It is controlling the number and precision of measurements required for an entire family of physical fields. Neither a fixed \(r\) nor a fixed circuit depth should be assumed to remain sufficient as the task grows.

### Step three

Train and evaluate an ideal simulated version at a deliberately small scale. Use it to test representation and optimisation, not hardware speedup. In parallel, run the identical classical encoder/decoder with structured classical coefficient maps. If those match the quantum representation at lower cost, identify what remains scientifically useful before enlarging the experiment.

### Step four

Replace exact expectation values by finite-shot estimates throughout the relevant evaluation, and, where feasible, training. Estimate how measurement noise changes field error, derivative error and rollout stability. Hardware noise tests should involve the computation actually used to make predictions, not only an isolated favourable circuit.

### Step five

Increase resolution and dimension separately. Demonstrate whether the same trained parameters support new grids and input sampling, and state when additional training or circuit parameters are needed. A resolution-transfer result is valuable, but not novel by itself.

### Step six

Attempt physical quantum execution only after identifying a regime worth testing. Before claiming acceleration, include circuit compilation, data loading, repetitions, discarded outcomes where applicable, classical decoding and comparable classical hardware. Separate unavoidable hardware execution time from incidental queue delays, and report both where operational performance matters.

The decisive output is an accuracy-cost relationship, not one favourable parameter count. If the quantum representation is accurate but resource-intensive, the result may support a representation study or a future-hardware resource analysis. It should not be described as an observed computational speedup.

## 11. Evidence needed for a strong methods paper

The central claim should specify what improves. Parameter efficiency, sample efficiency, approximation accuracy, memory, inference time and quantum-query complexity are different results.

For a model with an upfront preparation and training cost \(C_{\mathrm{off}}\), the relevant repeated-use accounting is

\[
C_{\mathrm{total}}(K)=C_{\mathrm{off}}+K C_{\mathrm{inf}}.
\]

Two methods should be compared at matched physical accuracy and the same output requirement. If both involve training, the break-even comparison uses the difference in their upfront costs. Training a quantum model is not automatically cheaper because inference involves few trainable gates.

The minimum evidence should include the following.

- Test configurations separated from model selection, with variability across training runs.
- Errors in the scientifically relevant field or observables, not quantum fidelity alone.
- Resolution, spatial dimension and input complexity varied independently.
- Classical parameter and activation memory, quantum resources, measurement counts and end-to-end timing or an explicitly conditional resource estimate.
- The same encoder/decoder with classical structured alternatives.
- Finite-shot behaviour and a transparent distinction between noiseless simulation, noisy simulation and hardware.
- A clear statement of the restricted PDE regime and unsuccessful cases.

The theory should address the mechanism of the proposed improvement. A universal-approximation theorem alone does not establish efficient representation, learnability or competitive inference. A useful result would bound field error and quantum resources under explicit regularity, representation and measurement assumptions, then test the quantities that those assumptions introduce.

Low-amplitude structure should remain a secondary diagnostic. Evaluate accuracy by amplitude range or in physically important weak components, without confusing low amplitude with high frequency. If normalisation or a different loss resolves the problem equally well classically, that is not evidence for a quantum-specific mechanism.

## 12. Decision

The quantum direction merits serious investigation, but the generic architectural space is already occupied. The most defensible project for full-field scientific machine learning is not a small quantum module appended to an FNO. It is a conditional operator designed around the joint cost of representing and extracting accurate physical fields.

Candidate one is the recommended starting point. Candidate two should be part of its scientific justification, because it tests whether the quantum component contributes something that a suitable classical representation does not. Candidate three is a separate, potentially stronger route to a genuine high-dimensional quantum-computation result if observable outputs are acceptable.

No reviewed result currently warrants promising a general quantum operator that simultaneously removes dimensionality dependence, handles arbitrary nonlinear PDE families, reconstructs full fields inexpensively and resolves arbitrarily small amplitudes. Conversely, the absence of such a result is not evidence that the research direction is empty. It identifies the precise assumptions and bottlenecks a substantive contribution would need to address.

The recommended commitment is therefore a focused quantum-operator feasibility study with field-level resource accounting, followed by architecture development only where the evidence supports a real advantage. The scientific contribution must be the demonstrated solution to a particular bottleneck, not the use of quantum terminology.

## 13. Evidence scope and uncertainty

The literature assessment covers material available by 11 September 2026. Peer-reviewed publications, accepted papers and preprints are distinguished where relevant. Preprint conclusions are not treated as established facts merely because their abstracts claim an advantage.

The closest operator papers were examined through accessible methods, experiments, implementation details and relevant appendices. NVQLS was read through its complete 31-page manuscript, including its complexity argument and timing tables. Long quantum algorithm papers were examined through the substantive sections and assumptions identified in the source notes, rather than every proof line. The 2026 Nature Machine Intelligence QuanONet paper was accessible through its abstract and official code, not its complete journal proofs.

The proposed gaps are limited to what the reviewed literature does not establish. They are not certificates that no related unpublished or differently named construction exists. A narrower prior-art review remains necessary once a precise circuit, decoder and theorem are selected.

The mathematical identities and experimental plans in Sections 6–11 are analytical proposals. They are not new benchmark results. No PDE training, quantum experiment or measured speedup was produced as part of this assessment.

## Sources

[^1]: Scott Aaronson. Quantum Machine Learning Algorithms. Read the Fine Print. Nature Physics 11, 291–293, 2015. [Author manuscript](https://www.scottaaronson.com/papers/qml.pdf). Input preparation, output interpretation and comparisons.

[^2]: Nishant Jain, Jonas Landman, Natansh Mathur and Iordanis Kerenidis. Quantum Fourier Networks for Solving Parametric PDEs. Quantum Science and Technology 9, 035026, 2024. [Preprint](https://arxiv.org/abs/2306.15415). Quantum Fourier architecture, unary resources and PDE experiments.

[^3]: Pengpeng Xiao, Muqing Zheng, Anran Jiao, Xiu Yang and Lu Lu. Quantum DeepONet. Neural operators accelerated by quantum computing. Quantum 9, 1761, 2025. [Full text](https://arxiv.org/html/2409.15683v2). Sections 2–4, encoding, tomography, training and numerical tests.

[^4]: Ruocheng Wang, Zhuo Xia, Ge Yan and Junchi Yan. QuanONet. Quantum Neural Operator with Application to Differential Equation. ICML, 2025. [Proceedings](https://proceedings.mlr.press/v267/wang25dq.html), [full manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wang25dq/wang25dq.pdf). Architecture, approximation claims, simulator and small hardware tests.

[^5]: Ruocheng Wang, Xiaoqiu Zhong, Zhuo Xia and Junchi Yan. Quantum neural operators with implicit quadratic frame and expressivity advantages. Nature Machine Intelligence, 3 September 2026. [Publisher](https://www.nature.com/articles/s42256-026-01289-7). Abstract and [official implementation](https://github.com/Wang-Ruocheng/QuanONet), including the latent-dimension scaling script.

[^6]: Paolo Marcandelli, Yuanchun He, Stefano Mariani, Martina Siena and Stefano Markidis. Partitioned Hybrid Quantum Fourier Neural Operators for Scientific Quantum Machine Learning. 2025. [Manuscript](https://arxiv.org/abs/2507.08746). Partitioned architecture and simulated experiments.

[^7]: Hongquan Wang, Hanshu Chen, Ilia Marchevsky and Zhuojia Fu. Quantum AS-DeepOnet. Quantum Attentive Stacked DeepONet for Solving 2D Evolution Equations. Preprint, February 2026. [Full text](https://arxiv.org/html/2603.02261v1). Two-dimensional evolution benchmarks and computational qualifications.

[^8]: Paolo Marcandelli, Stefano Mariani, Martina Siena and Stefano Markidis. Continuous-Variable Quantum Fourier Neural Operator for Solving Partial Differential Equations. Entropy 28(7), 737, 2026. [Publisher](https://www.mdpi.com/1099-4300/28/7/737), [accessible preprint](https://www.preprints.org/manuscript/202605.1199). Encoding, classical simulation and resolution-transfer experiments.

[^9]: Mateusz Papierz and collaborators. Hybrid Fourier Neural Operator for Surrogate Modeling of Laser Processing with a Quantum-Circuit Mixer. Preprint, April 2026. [Full text](https://arxiv.org/html/2604.04828v1). Sections III–IV, Table 4 and Appendix B.

[^10]: Chanyoung Kim, Myeonghwan Seong, Yujin Kim, Daniel K. Park and Youngjoon Hong. Neural Quantum Spectral Operator Learning for Solving Partial Differential Equations. Preprint, May 2026. [Full manuscript](https://arxiv.org/pdf/2605.27408). Conditional circuit generation, Appendices C–J and Tables 6–8.

[^11]: Muhammad Abid, Arth Sojitra, Bipin Tiwari and Omer San. Quantum SEDONet. Spectrally-Embedded Quantum Deep Operator Networks for Partial Differential Equations. Preprint, August 2026. [Manuscript](https://arxiv.org/abs/2608.27626). Boundary-adapted coordinate embeddings.

[^12]: Sofiene Jerbi, Casper Gyurik, Simon C. Marshall, Riccardo Molteni and Vedran Dunjko. Shadows of quantum machine learning. Nature Communications 15, 5676, 2024. [Full text](https://www.nature.com/articles/s41467-024-49877-8). Classical inference following quantum training and conditional learning separations.

[^13]: Keller, Schwabe and Eyring. Shadow models of a quantum model for cloud cover and the influence of finite sampling noise. Preprint, August 2026. [Full text](https://arxiv.org/html/2608.20076v1). Fourier/interpolation shadows, sampling and direct classical controls.

[^14]: Maida Wang, Xiao Xue, Mingyang Gao and Peter V. Coveney. Quantum-Informed Machine Learning for Predicting Spatiotemporal Chaos with Practical Quantum Advantage. Science Advances 12(16), 2026. [Accessible manuscript, version 5](https://arxiv.org/html/2507.19861v5). Quantum statistical modelling coupled to classical field prediction.

[^15]: Maida Wang and collaborators. Practical Quantum Advantage before Fault Tolerance via Quantum-Informed Machine Learning. Preprint, 2026. [Full text, version 4](https://arxiv.org/html/2606.13422v4), [bibliographic record](https://arxiv.org/abs/2606.13422). Scope of representation and measurement-access separations.

[^16]: Jiale Linghu, Hao Dong and Yangshuai Wang. Photonic Quantum Neural Fields for Physics-Informed Scientific Machine Learning. Version-one manuscript, June 2026. [Full text](https://arxiv.org/html/2606.18713v1). Trainable phase representation, phase-complexity tests and limitations. The current abstract record uses the title Trainable Photonic Measurement for Physics-Informed PDE Learning.

[^17]: Shi Jin, Nana Liu and Yue Yu. Quantum simulation of partial differential equations via Schrödingerization. Physical Review Letters 133, 230602, 2024. [Published manuscript](https://ins.sjtu.edu.cn/people/shijin/PS/PhysRevLett-JinLiuYu.pdf), [technical companion](https://arxiv.org/pdf/2212.14703). Transformation and quantum complexity assumptions.

[^18]: Haoze Song, Zhihao Li, Xiaobo Zhang, Zecheng Gan, Zhilu Lai and Wei Wang. Reformulating Neural Operators in d+1 Dimensions for Embedding Evolution. Preprint, 2025, revised June 2026. [Record](https://arxiv.org/abs/2505.11766). Classical auxiliary-dimension architecture, developed from a Schrödingerisation-inspired construction.

[^19]: Dong An, Di Fang, Stephen Jordan, Jin-Peng Liu, Guang Hao Low and Jiasu Wang. Efficient quantum algorithm for nonlinear reaction–diffusion equations and energy estimation. Communications in Mathematical Physics 404, 963–1020, 2023. [Full manuscript](https://arxiv.org/pdf/2205.01141). Sections 4 and 7, convergence and resource qualifications.

[^20]: Pedro C. S. Costa, Philipp Schleich, Mauro E. S. Morales and Dominic W. Berry. Further improving quantum algorithms for nonlinear differential equations via higher-order methods and rescaling. npj Quantum Information 11, 141, 2025. [Published paper](https://www.nature.com/articles/s41534-025-01084-z). Rescaling, integration and the maximum-norm/two-norm distinction.

[^21]: Jin-Peng Liu and collaborators. Efficient quantum algorithm for dissipative nonlinear differential equations. PNAS, 2021. [Full manuscript](https://arxiv.org/pdf/2011.03185). Dissipativity assumptions and worst-case nonlinear limitations.

[^22]: Dong An, Jin-Peng Liu, Daochen Wang and Qi Zhao. Quantum differential equation solvers. Limitations and fast-forwarding. Communications in Mathematical Physics 406, 189, 2025. [Full manuscript](https://arxiv.org/pdf/2211.05246). Sections 3–4, amplification, non-normality and time dependence.

[^23]: Jennings and collaborators. An end-to-end quantum algorithm for nonlinear fluid dynamics with bounded quantum advantage. Accepted by PRX Quantum in July 2026. [Full manuscript](https://arxiv.org/pdf/2512.03758). Sections 1.4, 4–5 and Appendix C.

[^24]: Tyler Kharazi, Ahmad M. Alkadri, Kranthi K. Mandadapu and K. Birgitta Whaley. Provable Quantum Speedups for Reaction-Rate Estimation in High-Dimensional Fokker-Planck Dynamics. Accepted by PRX Quantum, 21 July 2026. [Full manuscript](https://arxiv.org/html/2601.15523v2), [acceptance record](https://journals.aps.org/prxquantum/accepted/10.1103/r888-s8t3). Sections II–VI and relevant preparation/regularity appendices.

[^25]: François Golse, Shi Jin and Nana Liu. Quantum algorithms for uncertainty quantification. Application to partial differential equations. [Full manuscript](https://arxiv.org/pdf/2209.11220). Parameter lifting, ensemble outputs and cost comparisons.

[^26]: Jean Kossaifi, Nikola Kovachki, Kamyar Azizzadenesheli and Anima Anandkumar. Multi-Grid Tensorized Fourier Neural Operator for High-Resolution PDEs. [Manuscript](https://arxiv.org/abs/2310.00120). Classical parameter and domain compression.

[^27]: Xinling Yu and collaborators. Separable Operator Networks. TMLR, 2024. [Full text](https://arxiv.org/html/2407.11253v3). Coordinate separation and operator-training resources.

[^28]: Cerezo and collaborators. Does provable absence of barren plateaus imply classical simulability? Nature Communications, 2025. [Full text](https://arxiv.org/html/2312.09121v3). Qualified relationship between trainability and classical subspaces.

[^29]: Elies Gil-Fuster, Casper Gyurik, Adrián Pérez-Salinas and Vedran Dunjko. On the relation between trainability and dequantization of variational quantum learning models. ICLR, 2025. [Full text](https://arxiv.org/html/2406.07072v3). Counterexamples to a universal trainability-implies-simulability claim.

[^30]: Hsin-Yuan Huang and collaborators. Power of data in quantum machine learning. Nature Communications 12, 2631, 2021. [Full text](https://www.nature.com/articles/s41467-021-22539-9). Classical learning as a competitor to circuit simulation.

[^31]: Samuel Lanthaler, Roberto Molinaro, Patrik Hadorn and Siddhartha Mishra. Nonlinear Reconstruction for Operator Learning of PDEs with Discontinuities. ICLR, 2023. [Full paper](https://openreview.net/pdf?id=CrfhZAsJDsZ). Limitations of fixed linear reconstruction and nonlinear alternatives.

[^32]: Ryan Sweke and collaborators. Potential and limitations of random Fourier features for dequantizing quantum machine learning. Quantum 9, 1640, 2025. [Full text](https://arxiv.org/html/2309.11647v4). Dependence on frequency sampling and target alignment.

[^33]: Seongwook Shin, Yong Siah Teo and Hyunseok Jeong. Dequantizing quantum machine learning models using tensor networks. Physical Review Research 6, 023218, 2024. [Manuscript and bibliographic record](https://arxiv.org/abs/2307.06937). Structured classical representations of variational quantum models.
