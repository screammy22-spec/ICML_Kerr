# A conditional tensor-network operator for higher-dimensional PDEs

## 1. Recommendation

The recommended direction is a **conditional spectral tensor-network operator**. A neural network would map initial conditions, PDE coefficients and time to a compressed representation of the solution's Fourier coefficients. The representation would use a quantized tensor train, also called a matrix product state after binary tensorisation. Field values would be obtained by classical tensor contractions. No quantum processor, simulated quantum state vector, numerical prior or optimisation for an individual test configuration would be required.

The central design decision is to compress the predicted solution, not merely the weights of a neural network operating on a dense spatial grid. This addresses two different costs together. A wide Fourier spectrum need not require independently learned coefficients for every frequency combination, and training need not store a dense multichannel field at every hidden layer. Both benefits depend on the tensor ranks required by the solution family. They are architectural opportunities, not established performance results.

The scientific hypothesis is that a nonlinear map into input-dependent tensor factors can represent an important family of multidimensional PDE solutions more economically than a fixed linear output basis or a dense field representation. The strongest initial application is a finite-horizon family of complex nonlinear waves in two and three spatial dimensions. A later high-coordinate experiment must test genuinely coupled variables, not a collection of independent one-dimensional solutions.

This is a recommendation for a focused research programme, not a claim that the architecture is already a substantial methodological advance. Quantized Fourier features, tensor-network learning, conditional separated operators and adaptive tensor compression already exist. The proposal must improve the measured relationship between accuracy, memory and inference cost over those methods. Calling the same ingredients quantum-inspired would not establish originality. The most important precedents are compared below.[^1][^2][^3][^4]

The appropriate commitment is a small representation study followed by a conditional-learning prototype. A full training campaign should begin only if these establish useful compression and learnability. Confidence is high in the mathematical construction and its classical executability. Competitive accuracy, manageable ranks across difficult PDE families and sufficient methodological novelty remain empirical and research questions.

## 2. The problem being addressed

Three quantities must be distinguished. The spatial dimension is denoted by \(d\). The number of retained Fourier frequencies per spatial coordinate is \(m\). The complexity of the input family describes variation in initial conditions, coefficients and parameters. Increasing any of these can make learning harder, but they are not interchangeable.

A dense Fourier coefficient array contains \(m^d\) complex entries per output component. A conventional dense-grid hidden field with \(n\) points per coordinate and \(w\) real channels contains \(wn^d\) values. Reducing the number of trainable weights does not, by itself, eliminate that activation storage. F-FNO, tensorized FNO and domain-decomposition methods already address important parts of this problem. Their existence means that the comparison cannot be restricted to an unnecessarily large original FNO.[^5][^6]

For illustration, one float32 hidden field with 64 channels on a \(256^3\) grid occupies exactly 4 GiB before gradients, other layers or temporary workspaces. This is an arithmetic example, not a measured requirement of every neural operator. Conversely, a small parameter count says little about total training memory when dense activations dominate.

The proposed operator would return a compressed field representation first. It could then evaluate selected field locations, export a complete grid, or calculate suitable quantities through contractions. These are different output requirements. Generating every value on a grid still requires at least as much work as writing those values. Compression cannot make an explicitly requested \(n^d\)-point output have logarithmic output cost.

For 2D and 3D PDEs, full-grid output remains a realistic objective. For equations with dozens of independent coordinates, a compressed field and selected evaluations are normally the meaningful output. A method should not switch between these requirements while presenting one undifferentiated speedup.

## 3. Comparison with the closest literature

| Method | Established contribution relevant here | Distinction and consequence for this proposal |
| --- | --- | --- |
| Quantized Fourier features, AISTATS 2024 | Fourier features factor into small binary features, with tensor-network coefficient models and efficient evaluation | The proposed Fourier contraction is established mathematics. Input conditioning alone is not a secure novelty claim, since a joint regression model can also include input and time variables. |
| D-FNO, CMAME 2025 | Learns separated latent representations and uses directional Fourier operations, including a 3D elastic-wave application | Compressing intermediate fields and learning input-dependent factors are already established. This is a relevant practical competitor. |
| Tucker-FNO, ICLR 2026 | Uses tensor-decomposed operators with input-dependent directional factors | Its official plasticity implementation reconstructs a dense feature field before its final pointwise network. Binary coefficient tensorisation and direct contracted output remain distinctions, not proof of superiority. |
| SirenFNO, June 2026 preprint | Generates Fourier kernels with sinusoidal networks and functional CP, TT or Tucker factors | It compresses shared spectral kernels, rather than generating the solution coefficient tensor for each input. It still applies FNO operations to spatial feature fields. |
| TT Operator Inference, September 2025 preprint | Learns dynamics in compressed TT/QTT form | Its learned dynamics are numerically integrated. The proposed model instead generates a field at a specified time directly. |
| Functional hierarchical tensor operators, SISC 2025 | Learns a compressed Markov operator that acts on new input functions for high-coordinate Kolmogorov equations | Reusable compressed function-to-function prediction is not new. This is stronger prior art than single-solution tensor compression. |
| PuTT, ICML 2024 | Learns large visual fields in QTT form using progressive refinement | Large-volume QTT representation is demonstrated, but fitting an existing field is different from predicting a new PDE solution. |
| NOQS and Universal Neural Propagator, 2026 preprints | Conditional classical neural representations of driven quantum dynamics | Their outputs are spin-basis amplitudes or propagator elements. They do not directly establish efficient nonlinear continuous-field prediction. |

The comparison draws on the specific representation and inference mechanisms of these papers, not their use of the words quantum or operator.[^1][^3][^4][^7][^8][^9][^10][^11][^12]

Additional close work includes TDMD-DeepONet and its subsequent tensor-based time-extrapolation development. These already combine learned parameter dependence with tensor factors for space and time. Functional tensor-train neural networks also use products of neural coordinate functions for PDE approximation. Therefore, neither conditional tensor factors nor neural tensor cores should be presented as new in isolation.[^13][^14][^15]

The literature supports pursuing compressed solution families. It does not support announcing the first tensor-network neural operator or the first solver-free quantum-inspired surrogate.

## 4. Why use a quantum-inspired representation

The relevant connection to quantum computation is the matrix product state representation, not a need to execute quantum gates. Its internal dimensions describe the complexity of correlations across partitions of a tensor. In numerical analysis these are tensor-train ranks. They should not be described as physical quantum entanglement when the represented object is an ordinary PDE coefficient array.[^2]

Quantized means that an integer index is written using several small indices, usually binary digits. It does not mean reduced floating-point precision, quantisation of the physical field, or execution on qubits. For \(m=2^s\) frequencies in each of \(d\) coordinates, there are \(L=ds\) binary indices. These can be processed as a chain of small tensors.

A state-vector quantum simulator would generally store \(2^q\) complex amplitudes for \(q\) qubits. In complex128, the raw state occupies 16 GiB at 30 qubits and 512 GiB at 35 qubits, before training workspaces. A small simulated circuit can be a useful experimental model, but placing it inside a dense-grid architecture does not eliminate that architecture's spatial storage. NVIDIA's documentation makes the state-vector representation explicit.[^16]

Tensor-network circuit simulation can avoid full state-vector storage in suitable regimes. Its efficiency again depends on contraction structure and ranks. For the present objective, learning the tensor representation directly is a simpler starting point than introducing a circuit and then relying on its classical compressibility.

A Schrödingerisation-inspired operator is a different credible alternative, but not the recommended core. SKNO introduces an auxiliary embedding coordinate and structured operations while retaining spatial-grid dependence. That addresses representation design without directly solving the dense solution-storage problem pursued here.[^17]

## 5. The proposed architecture

### 5.1 Input and output

Let \(u_0(x)\) denote the initial field, \(a(x)\) any spatially varying coefficients, and \(\mu\) scalar parameters. For a second-order wave equation, the initial time derivative would be an additional input. The desired map is

\[
\mathcal G_\theta(u_0,a,\mu,t)(x)\approx u(x,t),
\qquad t\in[0,T].
\]

The initial model would use periodic rectangular spatial domains. This makes the Fourier basis and its error norms precise. Time would enter the conditioning network rather than becoming another dense grid axis. Several times can be evaluated together, but the cores must be generated for each input-time pair.

The trained map would not advance its previous output through time. This removes numerical integration of a learned vector field from inference, but does not guarantee temporal consistency, conservation or accurate extrapolation beyond \([0,T]\).

### 5.2 Input encoder

For a fully specified parametric initial-condition family, a small network can encode its parameters directly. That is appropriate for an initial feasibility test, but insufficient evidence for general function-to-function learning.

For sampled functions, the proposed starting encoder is a quadrature-based aggregation

\[
z=\rho_\theta\!\left(
\sum_{p=1}^{N_s}w_p\,
\phi_\theta(x_p,\operatorname{Re}u_0(x_p),
\operatorname{Im}u_0(x_p),a(x_p)),\mu
\right).
\]

The weights \(w_p\) approximate integration on the input domain. Coordinates receive explicit periodic features. A reasonable initial choice is a 256-dimensional aggregated representation, followed by a 128-dimensional conditioning vector. These are proposed pilot settings, not values established by the literature or already tested.

The encoder can process input samples in chunks. It avoids a succession of dense spatial hidden fields, but must still read the supplied samples and calculate their features. If the input is a dense \(n^d\)-point array, that cost remains. During training, chunking alone does not prevent automatic differentiation from retaining all sample features. Checkpointing or recomputation may be needed to bound that memory.

A fixed-size vector can also lose important input information. Increasing sensor resolution without increasing encoder capacity does not guarantee accurate operator learning.

The same encoder must be used in the initial decoder comparisons. Otherwise, an apparent advantage of the tensor representation could instead arise from different input information or encoding capacity. If the encoder is the limiting component, it should be revised before attributing failure to tensor ranks.

### 5.3 Fourier coefficient representation

For clarity, take normalized coordinates \(\xi_j=x_j/P_j\), with period \(P_j\), and \(m=2^s\). Define integer frequencies

\[
k_j\in\{-m/2,\ldots,m/2-1\}.
\]

The model represents a finite Fourier field

\[
\widehat u_\theta(x,t)=
\sum_{k}C_\theta(z,t)_k
\exp\!\left(2\pi i\sum_{j=1}^{d}k_j\xi_j\right).
\]

Write each shifted frequency as

\[
k_j+m/2=\sum_{b=0}^{s-1}2^b\beta_{jb},
\qquad \beta_{jb}\in\{0,1\}.
\]

Choose a fixed ordering of the resulting \(L=ds\) bits. The coefficient tensor is then represented by

\[
C_\theta(z,t)_{\beta_1\ldots\beta_L}
=G_1(z,t)[\beta_1]\cdots G_L(z,t)[\beta_L],
\]

where

\[
G_\ell[\beta_\ell]\in
\mathbb C^{r_{\ell-1}\times r_\ell},
\qquad r_0=r_L=1.
\]

This is the standard tensor-train representation applied to the predicted coefficients. The tensors \(G_\ell\) are called cores. Their internal dimensions \(r_\ell\) are the tensor ranks.[^2]

Every core depends on the input and time. Only making the final coefficient vector input-dependent would restrict the model to a fixed linear output space. Conditioning the interior factors allows a nonlinear family of fields. This is an architectural choice, not a theorem that the resulting family is easier to learn.

### 5.4 Core-generating network

A shared neural network would generate the cores

\[
G_\ell(z,t)=h_\theta(z,\gamma(t),e_\ell).
\]

Here \(\gamma(t)\) contains normalized time and a small set of sinusoidal time features. The descriptor \(e_\ell\) identifies the spatial axis, bit significance and chain position. The output is interpreted as real and imaginary parts of two matrices, one for each binary value.

The first prototype would use two hidden layers of width 128 and maximum rank 16, followed by rank 32 if required. To avoid redundant boundary dimensions, cap the ranks according to

\[
r_\ell\le\min(r_{\max},2^\ell,2^{L-\ell}).
\]

Using a shared generator prevents the trainable parameter count from automatically acquiring a factor equal to the number of cores. Generating the cores still takes work proportional to their number and size. Extending the trained model to unseen bit positions or a new spatial dimension is not guaranteed by sharing weights.

Products of poorly scaled matrices can create optimisation difficulties. Balanced initialisation and standard tensor orthogonalisation should be tested in the small prototype. Orthogonalising a representation changes its gauge, not the physical field. It does not make the learned PDE map unitary or energy-conserving.

The predicted core entries and the trainable network parameters are different quantities. A storage comparison must report both. A model generating a small compressed field can still have a comparatively large encoder or core generator.

### 5.5 Field evaluation without a dense coefficient array

For the bit at site \(\ell\), let \(j_\ell\) be its spatial axis and \(b_\ell\) its significance. Define

\[
B_\ell(x)=G_\ell[0]
+e^{2\pi i2^{b_\ell}\xi_{j_\ell}}G_\ell[1].
\]

The entire finite Fourier sum is then

\[
\widehat u_\theta(x,t)=
e^{-2\pi i(m/2)\sum_j\xi_j}
B_1(x)\cdots B_L(x).
\]

The scalar exponential centres the frequencies. Omitting it changes the represented field. This evaluation follows from binary factorisation of the Fourier features, already established in the AISTATS work. It is not a proposed new Fourier transform.[^1]

An efficient implementation should contract a row vector successively with the two core slices. It should not construct a separate rank-by-rank matrix for every output point. For example,

\[
v_{\ell+1}=v_\ell G_\ell[0]
+e^{2\pi i2^{b_\ell}\xi_{j_\ell}}
v_\ell G_\ell[1].
\]

The model returns the complex field directly. There is no conversion to measurement probabilities and no stochastic measurement process. For a real PDE, an initial implementation can take the real part of this field. A later nonredundant implementation can impose an explicit conjugate-symmetry convention. Nyquist frequencies require particular care when moving between a discrete grid and continuous coordinates.

### 5.6 Multiple fields and boundary conditions

A system such as reaction-diffusion can use a shared encoder and one coefficient tensor per physical component. This introduces a factor proportional to the number of components, not a new spatial dimension. Cross-component coupling is learned through the common input conditioning.

Periodic boundaries are built into the finite Fourier representation. They are not an incidental implementation detail. A nonperiodic Kerr domain would require a boundary-adapted representation, suitable continuation, or another explicitly justified basis. The initial proposal should not claim compatibility with arbitrary geometry or black-hole boundaries before this extension is developed.

## 6. Compression error and rank selection

Use the normalized spatial measure

\[
\|v\|_{L^2}^2=
\frac{1}{\prod_jP_j}\int |v(x)|^2\,dx.
\]

The selected Fourier functions are orthonormal in this measure. Consequently, for two coefficient tensors \(C\) and \(\widetilde C\), Parseval's identity gives

\[
\|\widehat u(C)-\widehat u(\widetilde C)\|_{L^2}
=\|C-\widetilde C\|_F.
\]

This equality applies to the complex field as represented. If only its real part is returned, the coefficient norm remains an upper bound on the resulting field error, but need not equal it unless the coefficient convention enforces a real field.

Standard tensor-train rounding can reduce the generated ranks while controlling the coefficient error. With binary cores and ranks bounded by \(r\), orthogonalisation and rounding have an \(O(Lr^3)\)-type cost. The usual singular-value truncation bounds concern representation error, not prediction error.[^2]

Thus a compression tolerance certifies how closely a smaller tensor reproduces the model's own prediction. It does not certify the PDE solution. The distinction can be written as

\[
\|u-\widehat u(\widetilde C)\|
\le
\underbrace{\|u-P_m u\|}_{\text{finite spectral bandwidth}}
+\underbrace{\|P_m u-\widehat u(C)\|}_{\text{prediction error}}
+\underbrace{\|\widehat u(C)-\widehat u(\widetilde C)\|}_{\text{compression error}}.
\]

Here \(P_m\) is projection onto the selected Fourier basis. Input information loss, limited representation capacity, training and generalisation all contribute to the middle term. This decomposition is elementary error accounting, not a new generalisation theorem.

An important extension is to control compression in a derivative-sensitive norm

\[
\|\delta u\|_{H^1}^2
=\sum_k\left(1+\sum_j(2\pi k_j/P_j)^2\right)|\delta C_k|^2.
\]

A practical first algorithm would generate candidate rounded tensors, calculate their actual weighted coefficient error through tensor contractions, and retain one that satisfies the specified budget. Multiplication by a coordinate frequency can be represented using its sum of binary contributions. Dense coefficient materialisation is therefore unnecessary in principle. The additional contractions and repeated rounding must be timed.

This is a proposed application of established tensor algebra. It is not claimed to yield the globally smallest ranks or an optimal approximation in \(H^1\). Developing a demonstrably better rank-allocation algorithm would be a possible methodological contribution, but ordinary rounding followed by an error check would not establish one by itself. Adaptive rank and tree selection have substantial prior art.[^18]

Post-generation rounding also does not reduce the cost of producing maximum-rank cores. Its savings apply to subsequent evaluation and storage. An early prototype should use fixed ranks first, then determine whether error-controlled rounding pays for itself at realistic output sizes.

## 7. Computational scaling and its limits

For one scalar complex field, the exact number of stored complex core entries is

\[
S=\sum_{\ell=1}^{L}2r_{\ell-1}r_\ell.
\]

The simplified bound is \(S=O(d\log m\,r^2)\). It is conditional on the required rank. It is not a dimension-independent approximation guarantee.

| Operation | Proposed cost, excluding constants |
| --- | --- |
| Read and encode the input | Depends on the supplied input representation, at least linear in the samples actually read |
| Generate cores | Neural-network cost for \(L\) sites, with output size \(S\) |
| Store the coefficient representation | \(O(S)\) |
| Evaluate one field point | \(O(Lr^2)\) |
| Evaluate \(Q\) field points directly | \(O(QLr^2)\) |
| Canonicalise and round | \(O(Lr^3)\) for bounded binary-core ranks |
| Write a complete grid | At least linear in the number of output values |

With careful contraction order, the coordinate-evaluation working state can be proportional to \(Qr\), and saved states for differentiation can be proportional to \(QLr\). A naive implementation that materialises all point-dependent matrices can instead consume \(QLr^2\) storage. These are implementation-level estimates. Actual peak memory includes gradients, core generation, library workspaces and input processing.

For example, at \(d=3\), \(m=512\), \(L=27\), with rank cap 32 and the admissible boundary ranks, the coefficient representation contains 37,544 complex entries. In complex64 this is approximately 0.286 MiB, compared with 1 GiB for the full \(512^3\) complex coefficient array. This is exact storage arithmetic for the assumed ranks. It is not a prediction that real PDE data will achieve those ranks, and it excludes every other part of the model.

The main risk is that the ranks required for useful accuracy may grow quickly with coupling, input roughness or propagation time. Generic coefficient arrays have exponentially large middle-cut ranks. Smoothness alone does not preclude this, since a finite Fourier polynomial can have an arbitrary coefficient array.

Full-grid inference needs particular attention. Direct contraction at millions of coordinates can be slower than constructing coefficients and applying an FFT. A second evaluation path should therefore be considered after the prototype. Existing QTT Fourier transforms can convert a compressed spectral tensor to a compressed grid tensor, subject to transform approximation and rank growth. Alternatively, coefficient reconstruction followed by an ordinary FFT may be faster when the complete dense output is required. Neither path is a new neural architecture, and each must include its memory and numerical error.[^19]

The reported inference time must include encoding, core generation, any rounding, conversion and output construction. The proposed method should not be called faster because only its core generator was timed.

### A compressed full-grid decoder

A concrete second-stage implementation would apply a fixed inverse-Fourier matrix product operator to the generated coefficient tensor, round the resulting physical-grid tensor, and reconstruct output values in chunks. This remains the same learned model. It introduces a numerical transform, not numerical PDE evolution.

The low-rank Fourier-transform construction is established. Its efficient representation requires careful tracking of input and output bit significance. Bit reversal should be handled through index labels, not an unnecessarily large permutation operator. The published transform study also uses a fitting-based contraction in its timing experiments. To preserve inference without per-instance optimisation, this proposal instead uses explicit operator-tensor multiplication followed by deterministic QR/SVD rounding.[^25]

For a tensor-product unitary positive-sign discrete Fourier transform \(F^+=\bigotimes_j F^+_{n_j}\), \(N=\prod_j n_j\) grid points, and Fourier-series coefficients arranged in the correct frequency order,

\[
u_{\mathrm{grid}}=\sqrt N\,F^+C^{\mathrm{pad}}.
\]

The transform acts separately along the spatial coordinates. It is not the one-dimensional \(N\)-point Fourier transform of a flattened multidimensional field.

An ordinary inverse FFT with its default \(1/N\) normalization instead requires multiplication by \(N\). The formula above assumes FFT frequency ordering. An alternative is to retain the nonnegative shifted indices from Section 5 and apply the centring phase after the transform. These conventions must not be mixed or the shift would be applied twice. Neither scale factor can be replaced by normalization of the field to unit amplitude.

Let \(L_g=\sum_j\log_2 n_j\) for a power-of-two output grid with \(n_j\ge m\) points in each direction. With padded coefficient rank \(r\), transform-operator rank \(\chi\), and a compatible binary ordering, the product has ranks at most \(\chi r\). A conservative application-and-rounding estimate is \(O(L_g(\chi r)^3)\). If the resulting grid tensor has rank \(\rho\), complete reconstruction using shared partial contractions has a conservative \(O(N\rho^2)\) bound. These estimates exclude the encoder and generator and remain conditional on rank growth. The first transform test should use \(n_j=m\), before adding larger output grids.

Grouping the bits of each spatial coordinate consecutively is attractive for this transform. A scale-interleaved ordering may compress coefficients better but can make a combined multidimensional transform much more expensive. Applying coordinate transforms separately avoids constructing their full product, without guaranteeing small intermediate ranks. The ordering comparison must therefore include output construction, not just coefficient storage.

For the normalized grid vector \(v=u_{\mathrm{grid}}/\sqrt N\), an operator approximation with \(\|\widetilde F-F^+\|_2\le\delta_F\) and subsequent rounding error \(\epsilon_r\) gives

\[
\|\widetilde v-v\|_2\le\delta_F\|C^{\mathrm{pad}}\|_2+\epsilon_r.
\]

This bound precedes the addition of prediction error. It does not establish exact norm conservation. Benchmark this compressed transform against direct coordinate contraction and ordinary inverse FFT reconstruction before selecting the production decoder.

## 8. Why this representation could work for waves

A broad spectrum and a large number of independent coefficients are different things. A structured spectrum may contain many frequencies while admitting a compact tensor representation. Conversely, a lower-bandwidth spectrum with strong nonseparable interactions can require large ranks. The proposal separates the frequency cutoff \(m\) from the correlation complexity represented by \(r\).

Translation provides a precise positive example. Translating a periodic field by \(a\) multiplies each Fourier coefficient by \(\exp(-2\pi i\sum_j k_j a_j/P_j)\). That factor separates across frequency bits. Multiplying the core slices by the corresponding phases therefore preserves the coefficient tensor's QTT ranks. The inverse translation gives the reverse rank bound, establishing equality.

This is a standard consequence of Fourier translation and tensor factorisation, not a novel theorem. It motivates testing moving wave packets and transport. It does not imply that scattering, nonlinear interaction or chaotic evolution preserves low rank.

One plane wave is also an insufficient test. Its coefficient tensor is exceptionally simple even at a high carrier frequency. Meaningful experiments must vary interference, nonseparable phase, spatial coupling and evolution time independently of the carrier frequency.

Existing tensor-network quantum dynamics already represents complex, coupled multidimensional wavefunctions. Existing quantum-inspired fluid calculations also show the importance of rank growth. These establish physical relevance while ruling out broad claims that phase-bearing high-dimensional fields have not previously been compressed.[^20][^21]

## 9. Training and small-amplitude structure

### 9.1 Supervision

The first model should use supervised numerical solutions with verified resolution and time-step convergence. There is no requirement to introduce a PDE-residual loss, a quantum-state training objective or a numerical correction target. Numerical calculations generate training examples offline, not an input field during inference.

Training should compare predicted fields or Fourier coefficients with targets. It should not minimise differences between independently decomposed teacher cores. Tensor cores are nonunique because adjacent cores can absorb mutually inverse transformations. A core-level loss can penalise two representations of the same field.

For the first decoder comparison, use one explicit relative field objective and include \(t=0\) examples. A suitable baseline is the sample average of

\[
\frac{\|\widehat u_\theta(t)-u(t)\|_{L^2}^2}
{\|u(t)\|_{L^2}^2+\epsilon^2A^2},
\]

where \(A\) is a defined reference amplitude scale and \(\epsilon\) prevents division by a nearly zero field. Approximate spatial integrals with sampled coordinates or use coefficient losses when validated coefficient targets are available. Coefficient targets must have a known compression error if they are stored in TT form.

Sampling coordinates reduces the training working set. It does not remove the cost of generating accurate labels, and it may miss rare local structures. Validation must include full-grid checks at affordable resolutions and deliberately selected regions, not only the points sampled during training.

### 9.2 What this does and does not solve

There is no mathematical amplitude threshold built into the complex tensor representation. Small nonzero coefficients can be represented. Nevertheless, limited ranks, floating-point cancellation, numerical label errors and the chosen loss can all produce an effective error floor.

Low amplitude is not the same as high spatial frequency. A weak slowly varying component can be ignored by a global squared-error objective, while a large high-frequency component receives substantial weight. Increasing bandwidth or changing the architecture does not automatically fix that objective imbalance.

If small-amplitude structure is a required secondary result, evaluate errors by target-amplitude range and consider a stabilised relative pointwise objective

\[
\mathcal L_{\mathrm{local}}=
\mathbb E\left[
\frac{|\widehat u_\theta-u|^2}
{|u|^2+\epsilon^2A^2}
\right].
\]

This is a proposed weighting choice, not a new architectural claim. The floor \(\epsilon A\) must exceed the relevant numerical uncertainty in the labels and must not be tuned on the test set. At zeros of the field, absolute error remains more informative than an unregularised relative error.

Ordinary coefficient \(L^2\) compression can discard a physically important weak component. Parseval does not prevent that. It also does not provide uniform pointwise accuracy, since a general bound contains a factor \(\sqrt{m^d}\). Compression tolerances should therefore be comfortably below the smallest scientifically important error scale, with separate weak-component validation.

This secondary issue should not drive the first architecture into multiple specialised branches. Establish useful dimensional scaling first, then determine whether the same representation supports the required amplitude range under a clearly defined objective.

## 10. Initial PDE programme

The recommended first physical family is the defocusing cubic nonlinear Schrödinger equation, including real spatial potentials

\[
i\partial_tu=-\tfrac12\Delta u+V(x)u+g|u|^2u,
\qquad g\ge0.
\]

It offers complex fields, phase-sensitive interference, nonlinear coupling and a direct 2D-to-3D extension. Its Gross-Pitaevskii form has an established physical interpretation and mature time-splitting spectral methods. A periodic benchmark is a controlled mathematical and computational test, not a claim to reproduce every trapping configuration of a condensate experiment.[^22]

The initial family should vary smooth initial amplitude and phase, interaction strength and nonseparable potentials. It should include mixtures of wave packets and smooth random fields, not only a single Gaussian or a small set of plane waves. Use a finite time interval for which the chosen discretisation is demonstrably converged.

This choice is motivated by the proposed complex spectral representation. It does not mean that only quantum-mechanical PDEs are relevant. A second independent application should be a stable coupled reaction-diffusion system in 2D and 3D, testing real interacting fields and dissipative pattern formation. Gray-Scott is a possible member of this programme, with its parameter regime fixed before comparisons. It would not require a different representation principle.

For a later genuine high-coordinate result, use a structured interacting-particle Kolmogorov equation or another explicitly defined phase-space problem. Relevant hierarchical tensor operators already exist and must be compared. Merely increasing a classical spatial equation to six coordinates without explaining its physical or mathematical meaning is less persuasive.[^9]

Kerr should remain a later application because its geometry and boundary treatment would add a second major development task. The first research question is whether the compressed operator can generalise accurately while avoiding dense intermediate fields.

## 11. Experiments that determine whether to proceed

### Stage A. Representation before learning

Generate a small development corpus, initially around 16 varied 2D configurations and a smaller 3D extension. These are proposed pilot sizes, not a sufficient publication dataset. For several times, compute Fourier coefficient tensors and their TT-SVD approximations at affordable resolutions.

Vary frequency cutoff, maximum rank and binary ordering separately. Compare coordinate-major ordering with interleaved spatial-axis bits. No ordering is uniformly optimal. Do not group every coordinate's bit into one local index for arbitrary \(d\), since that gives local size \(2^d\) and reintroduces exponential dependence.

Measure field error, derivative error, actual core storage and complete field reconstruction time. Compare with ordinary coordinate-wise TT, Tucker and a sparse retained Fourier representation. This asks whether binary factorisation is useful on the intended data before neural training can obscure the answer.

TT-SVD is not the globally best TT approximation, so its failure alone is not a proof that a rank is insufficient. For an actual impossibility diagnostic, inspect singular-value tails of the tensor matricisations. Any representation with a prescribed cut rank has an error lower bound given by the corresponding best matrix-approximation tail. If those lower bounds already exceed the intended accuracy at affordable ranks, the architecture cannot succeed at that rank. If only the TT-SVD upper bound is poor, investigate the gap before rejecting it.[^2]

This coefficient-rank rejection test applies directly to the initial complex-output model. If a real PDE is represented by the real part of an unconstrained complex tensor, its effective spectrum is conjugate-symmetrized and can have different ranks. The same raw-coefficient rejection test must not be transferred to that representation without modification.

This representation study must use a development set. Keep a separate test set untouched for later model comparison.

### Stage B. Conditional learning

Train a small model, initially with rank 16 and then 32 if the representation study supports it. A practical proposed start is 128 training configurations, 32 validation configurations and 32 separate test configurations. These numbers are an economical pilot, not an assertion of adequate data for every PDE family.

Split by complete initial-condition and coefficient configurations. Randomly separating time snapshots from the same trajectory would not test generalisation to new inputs. Include test times between training times, while reporting temporal extrapolation separately if it is attempted.

The decisive controls use an identical encoder with different decoders. Compare the conditional QTT head with a CP or ordinary tensor-train coefficient head and a conventional coordinate-conditioned neural decoder. A joint quantized-feature tensor regression model is also important, because it tests whether the core-generating network adds value beyond established tensor regression.

Where an explicit coefficient head fits comfortably, it provides a small-scale representation control. No large direct Kerr FNO is needed for this study. The goal is to isolate the proposed mechanism, not recreate a configuration known to exceed available memory.

If the reference coefficients compress well but the conditional model fails, inspect input information, conditioning capacity and optimisation. Good compression of individual solutions does not prove that a single network can generate their factors smoothly and accurately.

### Stage C. Practical operator comparison

Compare with at least one strong efficient spectral operator such as F-FNO or TFNO, and one close solution-factor method such as D-FNO or Tucker-FNO. The final choice should depend on compatible equations, public implementations and the same input and output requirements. SirenFNO is a relevant current comparator for claims about wide spectral support, although it remains a preprint.[^3][^4][^5][^6][^7]

Match accuracy rather than parameter count alone. Report training time, peak allocated and reserved GPU memory, host memory, total model parameters, generated core storage, and complete inference time. Separately report selected-point evaluation and full-grid output. Neither can substitute for the other.

Investigate rank growth with spatial dimension, nonlinearity, input roughness and propagation time. Include an intentionally difficult nonseparable family. An honest failure regime is useful evidence about the mechanism; it is not a reason to obscure otherwise successful results.

### Stage D. Decision

Proceed to a larger paper only if the conditional representation offers a reproducible advantage over the closest efficient alternatives. A compelling result would show a useful error-memory or error-time regime, explain why ranks remain manageable there, and demonstrate the effect on more than one physically distinct PDE family.

If the model saves storage but is slower for full-field construction, report that tradeoff and determine whether compressed access is genuinely useful. If there is no useful end-to-end advantage, the right response is to change the representation or stop this direction, not add quantum terminology.

## 12. Methodological contribution and publication scope

The proposed model is not simply an existing FNO with a quantum layer. Its hypothesis concerns learning directly in a compressed solution representation. However, the combination of a hypernetwork, QTT coefficients and standard rounding is currently an informed synthesis. A substantial ICML contribution cannot be guaranteed from that combination alone.

There are two defensible routes to a stronger methods result. One is a new, effective algorithm for assigning conditional ranks under physical error and computational budgets, with convincing evidence against existing adaptation schemes. The other is a demonstrated approximation and learning advantage for an important class of coupled PDE solution families, supported by analysis that predicts the observed rank scaling. These are research objectives, not results that can be asserted in advance.

A universal-approximation theorem would not be sufficient evidence of efficiency. Such a theorem may allow ranks, widths or training requirements to grow prohibitively. A more useful analysis would expose the dependence on coupling, bandwidth, input complexity and the selected tensor ordering.

Nor should the method claim that all high-dimensional PDEs have low tensor rank. Existing neural and polynomial surrogate comparisons show that the best representation can change with input regularity. The proposed model must compete on its own scientifically relevant regime.[^23]

The defensible starting claim is therefore deliberately specific.

> A conditional tensor-network operator is proposed to generate compressed Fourier representations of multidimensional PDE solutions directly from initial conditions and coefficients. The study will determine whether input-dependent tensor factors support accurate field prediction at lower end-to-end memory or computational cost than existing efficient operator architectures.

No prior-art search can certify that no equivalent unpublished or differently named model exists. A publication claim must be revisited once the implemented algorithm and its demonstrated contribution are precise.

## 13. CSD3 implementation and numerical safeguards

The architecture uses ordinary real or complex matrix operations, automatic differentiation, QR and SVD. These can run on classical GPUs. CSD3's documented Ampere nodes contain A100 GPUs with 80 GB memory, making them appropriate for an initial implementation. Actual memory usage still needs a batch-one pilot.[^24]

The first version should use one GPU, fixed ranks, small coordinate batches and no custom CUDA requirement. Complex64 is a plausible training format, with complex128 checks for contraction identities, cancellation-sensitive errors and compression validation. Do not assume that automatic mixed precision is adequate for very small waveform components.

Saved configuration metadata should include the Fourier convention, periods, frequency cutoff, bit ordering, rank profile, encoder sampling, normalization and floating-point precision. These determine what a checkpoint represents. A checkpoint without this information would be insufficient for a reliable comparison.

There is no reason to install a quantum SDK for the initial model. A tensor-network library may become useful for rounding and compressed Fourier transforms, but a small dense-reference implementation of the basic contractions should remain the correctness test.

## 14. Evidence scope

This assessment considers literature available by 11 September 2026. Peer-reviewed publications and 2025–2026 preprints are distinguished. Methods, computational assumptions and relevant experiments were examined rather than inferring architecture from titles.

The mathematical Fourier/QTT construction was checked against the AISTATS paper's main derivation and complexity proof. The accessible full methods of SirenFNO, TT Operator Inference, hierarchical tensor operators, NOQS, Universal Neural Propagator and related tensor methods informed the comparison. Tucker-FNO's official implementation was available, but its complete paper encountered an access restriction. D-FNO's detailed architecture was checked through indexed author-thesis sections and the institutional publication record. TDMD-DeepONet was accessible through the publisher preview rather than its complete derivation. No claim to have read inaccessible full texts is made.

A small independent arithmetic test of the stated centered Fourier contraction agreed with dense summation to approximately \(2\times10^{-17}\) in a two-dimensional example. The same test verified Parseval's identity to floating-point precision. This is a check of algebra and conventions only. No model was trained, no PDE accuracy result was generated and no CSD3 speedup was measured for the proposed architecture.

The recommended next action is Stage A followed by the smallest Stage B prototype if compression is promising. The existing Kerr model and manuscript need not be changed to perform this independent study.

## Sources

[^1]: Frederiek Wesel and Kim Batselier. Quantized Fourier and Polynomial Features for more Expressive Tensor Network Models. AISTATS, 2024. [Full paper](https://proceedings.mlr.press/v238/wesel24a/wesel24a.pdf). Sections 3–4 and Appendix B establish the feature factorisation and evaluation mechanism.

[^2]: Ivan V. Oseledets. Tensor-Train Decomposition. SIAM Journal on Scientific Computing 33, 2295–2317, 2011. [Full paper](https://users.math.msu.edu/users/iwenmark/Teaching/CMSE890/TENSOR_oseledets2011.pdf). Tensor ranks, matricisations, TT-SVD, rounding and tensor algebra.

[^3]: Kangjie Li and Wenjing Ye. D-FNO, a decomposed Fourier neural operator for large-scale parametric partial differential equations. Computer Methods in Applied Mechanics and Engineering 436, 117732, 2025. [Institutional publication record](https://researchportal.hkust.edu.hk/en/publications/d-fno-a-decomposed-fourier-neural-operator-for-large-scale-parame/), [author thesis](https://repository.hkust.edu.hk/ir/bitstream/1783.1-152385/1/1783.1-152385.pdf). Detailed thesis access was limited to indexed Chapter 5 and Appendix A text.

[^4]: Tucker-FNO. Tensor Tucker-Fourier Neural Operator and its Universal Approximation Theory. ICLR, 2026. [Paper record](https://openreview.net/forum?id=UJvkXnuozY), [official implementation](https://github.com/GuanchengZhou/Tucker-FNO), [inspected PDE model](https://raw.githubusercontent.com/GuanchengZhou/Tucker-FNO/main/PDE/Tucker_FNO_plas.py). Implementation-level comparison, with the paper-access limitation stated above.

[^5]: Alasdair Tran, Alexander Mathews, Lexing Xie and Cheng Soon Ong. Factorized Fourier Neural Operators. ICLR, 2023. [Paper](https://arxiv.org/abs/2111.13802), [official code](https://github.com/alasdairtran/fourierflow). Separable spectral layers and efficient operator architecture.

[^6]: Jean Kossaifi, Nikola Kovachki, Kamyar Azizzadenesheli and Anima Anandkumar. Multi-Grid Tensorized Fourier Neural Operator for High-Resolution PDEs. Transactions on Machine Learning Research, 2024. [Paper](https://arxiv.org/abs/2310.00120), [author publication page](https://research.nvidia.com/labs/lpr/publication/kossaifi2023multi/). Weight tensorisation and domain decomposition.

[^7]: Pengqing Shi, Jie Yin, Stephen Tierney and Junbin Gao. SirenFNO, Efficient and Full Frequency Learning of Fourier Neural Operators. Preprint, June 2026. [Full text](https://arxiv.org/html/2606.11518v1). Sections 4–5, generated kernels, functional decompositions and experiment definitions.

[^8]: Engin Danis, Duc Truong, Kim Ø. Rasmussen and Boian S. Alexandrov. Tensor-Train Operator Inference. Preprint, September 2025. [Full text](https://arxiv.org/html/2509.08071v1). Compressed learned operators and numerical time integration.

[^9]: Xun Tang, Leah Collis and Lexing Ying. Solving High-Dimensional Kolmogorov Backward Equations with Functional Hierarchical Tensor Operators. SIAM Journal on Scientific Computing 47, A613–A632, 2025. [Full preprint](https://arxiv.org/html/2404.08823v2), [journal manuscript](https://web.stanford.edu/~lexing/tensorKBE.pdf). Construction and application of compressed Markov operators.

[^10]: Sebastian B. Loeschcke and collaborators. Coarse-To-Fine Tensor Trains for Compact Visual Representations. ICML, 2024. [Proceedings](https://proceedings.mlr.press/v235/loeschcke24a.html), [full text](https://arxiv.org/html/2406.04332v1). Progressive QTT fitting and large-volume representation.

[^11]: Zihao Qi, Christopher Earls and Yang Peng. Neural Operator Quantum State, A Foundation Model for Quantum Dynamics. Preprint, March 2026. [Full text](https://arxiv.org/html/2603.25066v1). Conditional spin-amplitude representation and physics-based training.

[^12]: Zihao Qi, Christopher Earls and Yang Peng. Universal Neural Propagator. Preprint, May 2026. [Full text](https://arxiv.org/html/2605.05299v1). Conditional propagator-element representation and its initial-state application requirements.

[^13]: Yuanhong Chen, Yifan Lin, Xiang Sun, Chunxin Yuan and Zhen Gao. Tensor decomposition-based neural operator with dynamic mode decomposition for parameterized time-dependent problems. Journal of Computational Physics 533, 113996, 2025. [Publisher](https://www.sciencedirect.com/science/article/pii/S0021999125002797). Publisher preview, not the full derivation.

[^14]: Yuanhong Chen, Federico Pichi, Zhen Gao and Gianluigi Rozza. Time Extrapolation with Graph Convolutional Autoencoder and Tensor Train Decomposition. Preprint, November 2025. [Full text](https://arxiv.org/html/2511.23037v1). Conditional tensor reconstruction and online time-extrapolation algorithm.

[^15]: Yani Feng, Michael K. Ng, Kejun Tang and Zhiwen Zhang. Functional Tensor Train Neural Network for Solving High-Dimensional PDEs. Preprint, October 2025. [Full text](https://arxiv.org/html/2510.13386v1). Functional neural cores and separable PDE-loss calculations.

[^16]: NVIDIA. State Vector Algorithms. cuQuantum documentation. [Documentation](https://docs.nvidia.com/cuda/cuquantum/latest/custatevec/overview/statevector-algorithms.html). State-vector storage model. Memory examples in the report are independently calculated.

[^17]: Haoze Song and collaborators. Reformulating Neural Operators in d+1 Dimensions for Embedding Evolution. Revised preprint, June 2026. [Full text](https://arxiv.org/html/2505.11766v3). SKNO architecture and auxiliary-coordinate construction.

[^18]: Erwan Grelier, Anthony Nouy and Mathilde Chevreuil. Learning with Tree-Based Tensor Formats. Audited preprint version, 2019. [Full text](https://arxiv.org/html/1811.04455v2), [author manuscript](https://anthony-nouy.github.io/publications/1811.04455.pdf). Rank adaptation, tree selection and error-controlled compression.

[^19]: Marc K. Ritter, Yuriel Núñez Fernández, Markus Wallerberger, Jan von Delft, Hiroshi Shinaoka and Xavier Waintal. Quantics Tensor Cross Interpolation for High-Resolution, Parsimonious Representations of Multivariate Functions in Physics and Beyond. Physical Review Letters 132, 056501, 2024. [Full text](https://arxiv.org/html/2303.11819v2). Supplemental Section S-1 discusses compressed Fourier transformation, including rank qualifications and primary references.

[^20]: Micheline B. Soley, Paul Bergold, Alex A. Gorodetsky and Victor S. Batista. Functional Tensor-Train Chebyshev Method for Multidimensional Quantum Dynamics Simulations. Journal of Chemical Theory and Computation 18, 25–36, 2022. [Author manuscript](https://www.alexgorodetsky.com/static/papers/soley_bergold_gorodetsky_batista_jctc_2021.pdf), [publisher](https://pubs.acs.org/doi/10.1021/acs.jctc.1c00941). Coupled complex wavefunction evolution in functional tensor format.

[^21]: Nikita Gourianov and collaborators. A quantum inspired approach to exploit turbulence structures. Nature Computational Science 2, 30–37, 2022. [Full manuscript](https://arxiv.org/html/2106.05782v3). Structured fluid representation and rank-dependent computational considerations.

[^22]: Weizhu Bao, Dieter Jaksch and Peter A. Markowich. Numerical Solution of the Gross-Pitaevskii Equation for Bose-Einstein Condensation. Journal of Computational Physics 187, 318–342, 2003. [Manuscript](https://arxiv.org/abs/cond-mat/0303239). Physical equation and time-splitting spectral calculations in one, two and three dimensions.

[^23]: Josephine Westermann, Benno Huber, Thomas O'Leary-Roseberry and Jakob Zech. Performance of Neural and Polynomial Operator Surrogates. Preprint, April 2026. [Full text](https://arxiv.org/html/2604.00689v1). Input-regularity-dependent comparisons of neural and polynomial operator representations.

[^24]: University of Cambridge Research Computing Services. Ampere GPU Nodes. [CSD3 documentation](https://docs.hpc.cam.ac.uk/user-guide/a100.html). Classical hardware suitability, not a measurement of this proposed model.

[^25]: Jielun Chen, E. M. Stoudenmire and Steven R. White. Quantum Fourier Transform Has Small Entanglement. PRX Quantum 4, 040318, 2023. [Full text](https://arxiv.org/html/2210.08468v3). Fourier-transform tensor structure, bit reversal, error bounds and classical implementation.
