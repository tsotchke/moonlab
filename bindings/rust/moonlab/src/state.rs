//! Quantum state representation and manipulation.
//!
//! The [`QuantumState`] type provides a safe, RAII-managed wrapper around
//! the C quantum state, with automatic memory cleanup via Drop.
//!
//! [`StateView`] is the borrowed counterpart: the same gate and query
//! surface over a `quantum_state_t` the C library owns, handed to a Rust
//! callback for the duration of that callback and never freed by Rust.
//! [`NoiseContext`] pairs with it, carrying the `(noise, entropy)` handles
//! a callback needs to interleave error channels between its own gates.
//! Together they are the callback surface every C entry point that calls
//! back into Rust builds on; [`crate::vqe::CustomAnsatz`] is the first.
//!
//! # Example
//!
//! ```no_run
//! use moonlab::QuantumState;
//!
//! // Create a 3-qubit state initialized to |000⟩
//! let mut state = QuantumState::new(3).unwrap();
//!
//! // Apply gates with method chaining
//! state.h(0)    // Hadamard on qubit 0
//!      .cnot(0, 1)  // CNOT with control=0, target=1
//!      .cnot(0, 2); // CNOT with control=0, target=2
//!
//! // Now we have the GHZ state: (|000⟩ + |111⟩)/√2
//! let probs = state.probabilities();
//! // probs[0] ≈ 0.5 (|000⟩)
//! // probs[7] ≈ 0.5 (|111⟩)
//! ```

use crate::error::{QuantumError, Result};
use moonlab_sys as ffi;
use num_complex::Complex64;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ptr::NonNull;

/// Maximum number of qubits supported by the simulator.
pub const MAX_QUBITS: usize = 32;

/// A quantum state of N qubits.
///
/// This type provides safe access to quantum state operations including:
/// - Single-qubit gates (X, Y, Z, H, S, T, rotations)
/// - Two-qubit gates (CNOT, CZ, SWAP, controlled rotations)
/// - Multi-qubit gates (Toffoli, Fredkin, QFT)
/// - Measurements and probability queries
///
/// # Memory Management
///
/// The state is automatically freed when dropped, ensuring no memory leaks.
/// Clone creates a deep copy of the quantum state.
#[derive(Debug)]
pub struct QuantumState {
    /// Pointer to the C quantum_state_t structure.
    inner: NonNull<ffi::quantum_state_t>,
    /// Number of qubits (cached for quick access).
    num_qubits: usize,
}

// Safety: The underlying C state is not thread-safe, but we only allow
// mutable access through &mut self, making single-threaded use safe.
// For multi-threaded use, wrap in Arc<Mutex<QuantumState>>.
unsafe impl Send for QuantumState {}

/// A borrowed view of a quantum state the C library owns.
///
/// `StateView` carries the whole gate and query surface of
/// [`QuantumState`] -- the two share every method body through a single
/// macro -- but it owns nothing.  It has **no `Drop` impl**: it never
/// frees, never reallocates, and never hands out a `&mut QuantumState`
/// that `std::mem::replace` could drop out from under the C library.
/// The ownership-specific verbs ([`QuantumState::new`], `Clone`, `Drop`)
/// exist on [`QuantumState`] alone.
///
/// # Lifetime rule
///
/// A `StateView` is valid **only for the duration of the callback that
/// received it**.  The C caller owns the underlying `quantum_state_t` and
/// may free or reuse it the moment the callback returns, so a view that
/// outlived the call would be a dangling pointer.
///
/// The `'a` lifetime parameter enforces this at compile time rather than
/// by convention: the callback signature binds `'a` to the call itself
/// (it is higher-ranked over the callback's argument), so the borrow
/// checker rejects any attempt to store the view, return it, or move it
/// into a longer-lived container.  Nothing at run time has to check.
///
/// ```compile_fail
/// use moonlab::state::StateView;
/// use moonlab::vqe::CustomAnsatz;
///
/// // A slot that outlives the callback cannot hold the view.
/// let mut escaped: Option<&mut StateView<'static>> = None;
/// let _ansatz = CustomAnsatz::new(1, 1, move |view, _params, _noise| {
///     escaped = Some(view); // borrowed value does not live long enough
///     Ok(())
/// });
/// ```
///
/// The same circuit body without the escape compiles and runs:
///
/// ```no_run
/// use moonlab::vqe::CustomAnsatz;
///
/// let ansatz = CustomAnsatz::new(1, 1, |view, params, noise| {
///     view.ry(0, params[0]);
///     noise.apply_single_qubit(view, 0);
///     Ok(())
/// }).unwrap();
/// ```
///
/// A `StateView` is neither `Send` nor `Sync`: the C state it points at is
/// not thread-safe and the borrow belongs to one callback invocation.
#[derive(Debug)]
pub struct StateView<'a> {
    /// Pointer to the C quantum_state_t structure, owned by the caller.
    inner: NonNull<ffi::quantum_state_t>,
    /// Number of qubits (cached for quick access).
    num_qubits: usize,
    /// Ties the view to the callback invocation that produced it and
    /// keeps the type invariant in the state type, `!Send` and `!Sync`.
    _marker: PhantomData<&'a mut ffi::quantum_state_t>,
}

impl StateView<'_> {
    /// Wrap a borrowed `quantum_state_t` for the duration of `'a`.
    ///
    /// # Safety
    ///
    /// * `ptr` must be non-null and point at a live, initialised
    ///   `quantum_state_t` of exactly `num_qubits` qubits.
    /// * The pointee must stay live and must not be mutated through any
    ///   other alias for all of `'a`.
    /// * `'a` must not outlive the C call that lent the pointer.
    ///
    /// This is the only constructor, and it is crate-private: outside the
    /// crate a `StateView` can only be obtained as a callback argument,
    /// where the trampoline has already discharged these obligations.
    pub(crate) unsafe fn from_raw(ptr: *mut ffi::quantum_state_t, num_qubits: usize) -> Self {
        Self {
            inner: NonNull::new(ptr).expect("StateView::from_raw called with a null state pointer"),
            num_qubits,
            _marker: PhantomData,
        }
    }
}

/// Every operation that needs nothing but `inner` and `num_qubits`.
///
/// Invoked once for [`QuantumState`] and once for [`StateView`], so each
/// gate, query and expectation value exists in exactly one place and the
/// two types cannot drift apart.  Anything ownership-specific -- creating,
/// cloning, freeing or reallocating a state -- lives outside this macro on
/// [`QuantumState`], which is why [`StateView`] does not (and must not)
/// deref to it.
macro_rules! impl_state_ops {
    ($t:ty) => {
        impl $t {
            /// Get the number of qubits in this state.
            #[inline]
            pub fn num_qubits(&self) -> usize {
                self.num_qubits
            }

            /// Get the dimension of the state vector (2^n).
            #[inline]
            pub fn state_dim(&self) -> usize {
                1 << self.num_qubits
            }

            /// Get a reference to the underlying state pointer.  Crate-only
            /// so sibling modules (`fusion`, future `clifford` etc.) can
            /// pass the raw pointer back through FFI without going through
            /// the safe gate API.
            #[inline]
            pub(crate) fn as_ptr(&self) -> *mut ffi::quantum_state_t {
                self.inner.as_ptr()
            }

            /// Check if a qubit index is valid.
            fn check_qubit(&self, qubit: usize) -> Result<()> {
                if qubit >= self.num_qubits {
                    Err(QuantumError::InvalidQubit {
                        index: qubit,
                        max: self.num_qubits,
                    })
                } else {
                    Ok(())
                }
            }

            /// Get the probability of measuring each basis state.
            ///
            /// Returns a vector of length 2^n where entry i is the probability
            /// of measuring the state |i⟩ (in binary).
            ///
            /// # Example
            ///
            /// ```no_run
            /// use moonlab::QuantumState;
            ///
            /// let mut state = QuantumState::new(2).unwrap();
            /// state.h(0);  // Create superposition on qubit 0
            ///
            /// let probs = state.probabilities();
            /// // probs[0] ≈ 0.5 (|00⟩)
            /// // probs[1] ≈ 0.5 (|01⟩)  Note: qubit 0 is LSB
            /// ```
            pub fn probabilities(&self) -> Vec<f64> {
                let dim = self.state_dim();
                let mut probs = vec![0.0; dim];

                unsafe {
                    let state = self.inner.as_ref();
                    for i in 0..dim {
                        let amp = *state.amplitudes.add(i);
                        let re = amp.re;
                        let im = amp.im;
                        probs[i] = re * re + im * im;
                    }
                }

                probs
            }

            /// Get the complex amplitudes of the state vector.
            ///
            /// Returns a vector of length 2^n containing the amplitude for each
            /// computational basis state.
            pub fn amplitudes(&self) -> Vec<Complex64> {
                let dim = self.state_dim();
                let mut amps = Vec::with_capacity(dim);

                unsafe {
                    let state = self.inner.as_ref();
                    for i in 0..dim {
                        let amp = *state.amplitudes.add(i);
                        amps.push(Complex64::new(amp.re, amp.im));
                    }
                }

                amps
            }

            /// Get the probability of measuring qubit in state |0⟩.
            pub fn prob_zero(&self, qubit: usize) -> Result<f64> {
                self.check_qubit(qubit)?;
                unsafe {
                    Ok(ffi::measurement_probability_zero(
                        self.as_ptr(),
                        qubit as i32,
                    ))
                }
            }

            /// Get the probability of measuring qubit in state |1⟩.
            pub fn prob_one(&self, qubit: usize) -> Result<f64> {
                self.check_qubit(qubit)?;
                unsafe {
                    Ok(ffi::measurement_probability_one(
                        self.as_ptr(),
                        qubit as i32,
                    ))
                }
            }

            /// Compute the entanglement entropy for a bipartition.
            ///
            /// The subsystem A is defined by the given qubit indices.
            /// Returns the von Neumann entropy S(ρ_A) in bits.
            pub fn entanglement_entropy(&self, subsystem_a: &[usize]) -> Result<f64> {
                for &q in subsystem_a {
                    self.check_qubit(q)?;
                }

                let indices: Vec<i32> = subsystem_a.iter().map(|&q| q as i32).collect();

                unsafe {
                    Ok(ffi::quantum_state_entanglement_entropy(
                        self.as_ptr(),
                        indices.as_ptr(),
                        indices.len(),
                    ))
                }
            }

            /// Concurrence of a 2-qubit pure state, C in [0, 1].
            /// Returns Err for states with num_qubits != 2.
            pub fn concurrence(&self) -> Result<f64> {
                if self.num_qubits != 2 {
                    return Err(QuantumError::InvalidQubit { index: 0, max: 2 });
                }
                Ok(unsafe { ffi::entanglement_concurrence_2qubit(self.as_ptr()) })
            }

            /// Negativity of a 2-qubit pure state, N in [0, 1/2].
            /// Returns Err for states with num_qubits != 2.
            pub fn negativity(&self) -> Result<f64> {
                if self.num_qubits != 2 {
                    return Err(QuantumError::InvalidQubit { index: 0, max: 2 });
                }
                Ok(unsafe { ffi::entanglement_negativity_2qubit(self.as_ptr()) })
            }

            /// Quantum mutual information `I(A : B) = S(A) + S(B) - S(AB)`
            /// in bits.  `qubits_a` and `qubits_b` must be disjoint; any
            /// qubit not in `A u B` is traced out first.  On a pure state of
            /// `A u B`, `I = 2 S(A)`.
            pub fn mutual_information(
                &self,
                qubits_a: &[usize],
                qubits_b: &[usize],
            ) -> Result<f64> {
                for &q in qubits_a.iter().chain(qubits_b.iter()) {
                    self.check_qubit(q)?;
                }
                let a: Vec<i32> = qubits_a.iter().map(|&q| q as i32).collect();
                let b: Vec<i32> = qubits_b.iter().map(|&q| q as i32).collect();
                Ok(unsafe {
                    ffi::entanglement_mutual_information(
                        self.as_ptr(),
                        a.as_ptr(),
                        a.len() as i32,
                        b.as_ptr(),
                        b.len() as i32,
                    )
                })
            }

            /// Compute the purity of the state: Tr(ρ²).
            ///
            /// Returns 1.0 for pure states, < 1.0 for mixed states.
            pub fn purity(&self) -> f64 {
                unsafe { ffi::quantum_state_purity(self.as_ptr()) }
            }

            /// Compute the von Neumann entropy of the full state.
            pub fn entropy(&self) -> f64 {
                unsafe { ffi::quantum_state_entropy(self.as_ptr()) }
            }

            /// Reset the state to |0...0⟩.
            ///
            /// Rewrites the existing amplitude buffer in place; it neither
            /// frees nor reallocates, so a borrowed view may call it.
            pub fn reset(&mut self) -> &mut Self {
                unsafe {
                    ffi::quantum_state_reset(self.as_ptr());
                }
                self
            }

            // ================================================================
            // SINGLE-QUBIT GATES
            // ================================================================

            /// Apply Pauli-X (NOT) gate to a qubit.
            pub fn x(&mut self, qubit: usize) -> &mut Self {
                if self.check_qubit(qubit).is_ok() {
                    unsafe {
                        ffi::gate_pauli_x(self.as_ptr(), qubit as i32);
                    }
                }
                self
            }

            /// Apply Pauli-Y gate to a qubit.
            pub fn y(&mut self, qubit: usize) -> &mut Self {
                if self.check_qubit(qubit).is_ok() {
                    unsafe {
                        ffi::gate_pauli_y(self.as_ptr(), qubit as i32);
                    }
                }
                self
            }

            /// Apply Pauli-Z gate to a qubit.
            pub fn z(&mut self, qubit: usize) -> &mut Self {
                if self.check_qubit(qubit).is_ok() {
                    unsafe {
                        ffi::gate_pauli_z(self.as_ptr(), qubit as i32);
                    }
                }
                self
            }

            /// Apply Hadamard gate to a qubit.
            ///
            /// Creates superposition: H|0⟩ = (|0⟩ + |1⟩)/√2
            pub fn h(&mut self, qubit: usize) -> &mut Self {
                if self.check_qubit(qubit).is_ok() {
                    unsafe {
                        ffi::gate_hadamard(self.as_ptr(), qubit as i32);
                    }
                }
                self
            }

            /// Apply S gate (phase gate, √Z) to a qubit.
            pub fn s(&mut self, qubit: usize) -> &mut Self {
                if self.check_qubit(qubit).is_ok() {
                    unsafe {
                        ffi::gate_s(self.as_ptr(), qubit as i32);
                    }
                }
                self
            }

            /// Apply S† gate (inverse of S) to a qubit.
            pub fn sdg(&mut self, qubit: usize) -> &mut Self {
                if self.check_qubit(qubit).is_ok() {
                    unsafe {
                        ffi::gate_s_dagger(self.as_ptr(), qubit as i32);
                    }
                }
                self
            }

            /// Apply T gate (π/8 gate, √S) to a qubit.
            pub fn t(&mut self, qubit: usize) -> &mut Self {
                if self.check_qubit(qubit).is_ok() {
                    unsafe {
                        ffi::gate_t(self.as_ptr(), qubit as i32);
                    }
                }
                self
            }

            /// Apply T† gate (inverse of T) to a qubit.
            pub fn tdg(&mut self, qubit: usize) -> &mut Self {
                if self.check_qubit(qubit).is_ok() {
                    unsafe {
                        ffi::gate_t_dagger(self.as_ptr(), qubit as i32);
                    }
                }
                self
            }

            /// Apply rotation around X-axis by angle theta.
            pub fn rx(&mut self, qubit: usize, theta: f64) -> &mut Self {
                if self.check_qubit(qubit).is_ok() {
                    unsafe {
                        ffi::gate_rx(self.as_ptr(), qubit as i32, theta);
                    }
                }
                self
            }

            /// Apply rotation around Y-axis by angle theta.
            pub fn ry(&mut self, qubit: usize, theta: f64) -> &mut Self {
                if self.check_qubit(qubit).is_ok() {
                    unsafe {
                        ffi::gate_ry(self.as_ptr(), qubit as i32, theta);
                    }
                }
                self
            }

            /// Apply rotation around Z-axis by angle theta.
            pub fn rz(&mut self, qubit: usize, theta: f64) -> &mut Self {
                if self.check_qubit(qubit).is_ok() {
                    unsafe {
                        ffi::gate_rz(self.as_ptr(), qubit as i32, theta);
                    }
                }
                self
            }

            /// Apply phase gate with custom phase angle.
            pub fn phase(&mut self, qubit: usize, phi: f64) -> &mut Self {
                if self.check_qubit(qubit).is_ok() {
                    unsafe {
                        ffi::gate_phase(self.as_ptr(), qubit as i32, phi);
                    }
                }
                self
            }

            /// Apply arbitrary single-qubit unitary U3(θ, φ, λ).
            pub fn u3(&mut self, qubit: usize, theta: f64, phi: f64, lambda: f64) -> &mut Self {
                if self.check_qubit(qubit).is_ok() {
                    unsafe {
                        ffi::gate_u3(self.as_ptr(), qubit as i32, theta, phi, lambda);
                    }
                }
                self
            }

            // ================================================================
            // TWO-QUBIT GATES
            // ================================================================

            /// Apply CNOT (controlled-X) gate.
            ///
            /// Flips target if control is |1⟩.
            pub fn cnot(&mut self, control: usize, target: usize) -> &mut Self {
                if self.check_qubit(control).is_ok() && self.check_qubit(target).is_ok() {
                    if control != target {
                        unsafe {
                            ffi::gate_cnot(self.as_ptr(), control as i32, target as i32);
                        }
                    }
                }
                self
            }

            /// Apply CX gate (alias for CNOT).
            #[inline]
            pub fn cx(&mut self, control: usize, target: usize) -> &mut Self {
                self.cnot(control, target)
            }

            /// Apply CZ (controlled-Z) gate.
            pub fn cz(&mut self, control: usize, target: usize) -> &mut Self {
                if self.check_qubit(control).is_ok() && self.check_qubit(target).is_ok() {
                    if control != target {
                        unsafe {
                            ffi::gate_cz(self.as_ptr(), control as i32, target as i32);
                        }
                    }
                }
                self
            }

            /// Apply CY (controlled-Y) gate.
            pub fn cy(&mut self, control: usize, target: usize) -> &mut Self {
                if self.check_qubit(control).is_ok() && self.check_qubit(target).is_ok() {
                    if control != target {
                        unsafe {
                            ffi::gate_cy(self.as_ptr(), control as i32, target as i32);
                        }
                    }
                }
                self
            }

            /// Apply SWAP gate.
            pub fn swap(&mut self, qubit1: usize, qubit2: usize) -> &mut Self {
                if self.check_qubit(qubit1).is_ok() && self.check_qubit(qubit2).is_ok() {
                    if qubit1 != qubit2 {
                        unsafe {
                            ffi::gate_swap(self.as_ptr(), qubit1 as i32, qubit2 as i32);
                        }
                    }
                }
                self
            }

            /// Apply controlled-RX rotation.
            pub fn crx(&mut self, control: usize, target: usize, theta: f64) -> &mut Self {
                if self.check_qubit(control).is_ok() && self.check_qubit(target).is_ok() {
                    if control != target {
                        unsafe {
                            ffi::gate_crx(self.as_ptr(), control as i32, target as i32, theta);
                        }
                    }
                }
                self
            }

            /// Apply controlled-RY rotation.
            pub fn cry(&mut self, control: usize, target: usize, theta: f64) -> &mut Self {
                if self.check_qubit(control).is_ok() && self.check_qubit(target).is_ok() {
                    if control != target {
                        unsafe {
                            ffi::gate_cry(self.as_ptr(), control as i32, target as i32, theta);
                        }
                    }
                }
                self
            }

            /// Apply controlled-RZ rotation.
            pub fn crz(&mut self, control: usize, target: usize, theta: f64) -> &mut Self {
                if self.check_qubit(control).is_ok() && self.check_qubit(target).is_ok() {
                    if control != target {
                        unsafe {
                            ffi::gate_crz(self.as_ptr(), control as i32, target as i32, theta);
                        }
                    }
                }
                self
            }

            /// Apply controlled phase gate.
            pub fn cphase(&mut self, control: usize, target: usize, phi: f64) -> &mut Self {
                if self.check_qubit(control).is_ok() && self.check_qubit(target).is_ok() {
                    if control != target {
                        unsafe {
                            ffi::gate_cphase(self.as_ptr(), control as i32, target as i32, phi);
                        }
                    }
                }
                self
            }

            // ================================================================
            // MULTI-QUBIT GATES
            // ================================================================

            /// Apply Toffoli (CCNOT) gate.
            pub fn toffoli(
                &mut self,
                control1: usize,
                control2: usize,
                target: usize,
            ) -> &mut Self {
                if self.check_qubit(control1).is_ok()
                    && self.check_qubit(control2).is_ok()
                    && self.check_qubit(target).is_ok()
                {
                    unsafe {
                        ffi::gate_toffoli(
                            self.as_ptr(),
                            control1 as i32,
                            control2 as i32,
                            target as i32,
                        );
                    }
                }
                self
            }

            /// Apply Toffoli gate (alias).
            #[inline]
            pub fn ccx(&mut self, control1: usize, control2: usize, target: usize) -> &mut Self {
                self.toffoli(control1, control2, target)
            }

            /// Apply Fredkin (CSWAP) gate.
            pub fn fredkin(&mut self, control: usize, target1: usize, target2: usize) -> &mut Self {
                if self.check_qubit(control).is_ok()
                    && self.check_qubit(target1).is_ok()
                    && self.check_qubit(target2).is_ok()
                {
                    unsafe {
                        ffi::gate_fredkin(
                            self.as_ptr(),
                            control as i32,
                            target1 as i32,
                            target2 as i32,
                        );
                    }
                }
                self
            }

            /// Apply Fredkin gate (alias).
            #[inline]
            pub fn cswap(&mut self, control: usize, target1: usize, target2: usize) -> &mut Self {
                self.fredkin(control, target1, target2)
            }

            /// Apply Quantum Fourier Transform to specified qubits.
            ///
            /// # Arguments
            /// * `qubits` - Slice of qubit indices to apply QFT to
            pub fn qft(&mut self, qubits: &[usize]) -> &mut Self {
                // Validate all qubits
                for &q in qubits {
                    if self.check_qubit(q).is_err() {
                        return self;
                    }
                }
                let indices: Vec<i32> = qubits.iter().map(|&q| q as i32).collect();
                unsafe {
                    ffi::gate_qft(self.as_ptr(), indices.as_ptr(), indices.len());
                }
                self
            }

            /// Apply inverse Quantum Fourier Transform to specified qubits.
            ///
            /// # Arguments
            /// * `qubits` - Slice of qubit indices to apply inverse QFT to
            pub fn iqft(&mut self, qubits: &[usize]) -> &mut Self {
                // Validate all qubits
                for &q in qubits {
                    if self.check_qubit(q).is_err() {
                        return self;
                    }
                }
                let indices: Vec<i32> = qubits.iter().map(|&q| q as i32).collect();
                unsafe {
                    ffi::gate_iqft(self.as_ptr(), indices.as_ptr(), indices.len());
                }
                self
            }

            // ================================================================
            // MEASUREMENT
            // ================================================================

            /// Compute expectation value of Z operator on a qubit.
            ///
            /// Returns ⟨ψ|Z|ψ⟩ ∈ [-1, 1].
            pub fn expectation_z(&self, qubit: usize) -> Result<f64> {
                self.check_qubit(qubit)?;
                unsafe { Ok(ffi::measurement_expectation_z(self.as_ptr(), qubit as i32)) }
            }

            /// Compute expectation value of X operator on a qubit.
            pub fn expectation_x(&self, qubit: usize) -> Result<f64> {
                self.check_qubit(qubit)?;
                unsafe { Ok(ffi::measurement_expectation_x(self.as_ptr(), qubit as i32)) }
            }

            /// Compute expectation value of Y operator on a qubit.
            pub fn expectation_y(&self, qubit: usize) -> Result<f64> {
                self.check_qubit(qubit)?;
                unsafe { Ok(ffi::measurement_expectation_y(self.as_ptr(), qubit as i32)) }
            }

            /// Compute ZZ correlation between two qubits.
            ///
            /// Returns ⟨ψ|Z_i Z_j|ψ⟩.
            pub fn correlation_zz(&self, qubit_i: usize, qubit_j: usize) -> Result<f64> {
                self.check_qubit(qubit_i)?;
                self.check_qubit(qubit_j)?;
                unsafe {
                    Ok(ffi::measurement_correlation_zz(
                        self.as_ptr(),
                        qubit_i as i32,
                        qubit_j as i32,
                    ))
                }
            }
        }
    };
}

impl_state_ops!(QuantumState);
impl_state_ops!(StateView<'_>);

impl QuantumState {
    /// Create a new quantum state initialized to |0...0⟩.
    ///
    /// # Arguments
    ///
    /// * `num_qubits` - Number of qubits (1-32)
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - `num_qubits` is 0 or greater than 32
    /// - Memory allocation fails
    ///
    /// # Example
    ///
    /// ```no_run
    /// use moonlab::QuantumState;
    ///
    /// let state = QuantumState::new(4).unwrap();
    /// assert_eq!(state.num_qubits(), 4);
    /// assert_eq!(state.state_dim(), 16); // 2^4
    /// ```
    pub fn new(num_qubits: usize) -> Result<Self> {
        if num_qubits == 0 || num_qubits > MAX_QUBITS {
            return Err(QuantumError::InvalidQubit {
                index: num_qubits,
                max: MAX_QUBITS,
            });
        }

        unsafe {
            let mut state = MaybeUninit::<ffi::quantum_state_t>::uninit();
            let result = ffi::quantum_state_init(state.as_mut_ptr(), num_qubits);

            if result != 0 {
                return Err(QuantumError::AllocationFailed(num_qubits));
            }

            let state_ptr = Box::into_raw(Box::new(state.assume_init()));

            Ok(Self {
                inner: NonNull::new(state_ptr).ok_or(QuantumError::NullPointer)?,
                num_qubits,
            })
        }
    }
}

impl Clone for QuantumState {
    fn clone(&self) -> Self {
        unsafe {
            let mut new_state = MaybeUninit::<ffi::quantum_state_t>::uninit();
            ffi::quantum_state_clone(new_state.as_mut_ptr(), self.as_ptr());

            let state_ptr = Box::into_raw(Box::new(new_state.assume_init()));

            Self {
                inner: NonNull::new(state_ptr).expect("Clone returned null"),
                num_qubits: self.num_qubits,
            }
        }
    }
}

impl Drop for QuantumState {
    fn drop(&mut self) {
        unsafe {
            ffi::quantum_state_free(self.as_ptr());
            // The Box was created in new(), so we need to deallocate it
            let _ = Box::from_raw(self.inner.as_ptr());
        }
    }
}

/// A borrowed `(noise model, entropy source)` pair handed to a callback.
///
/// This is the second half of the callback surface: [`StateView`] is the
/// state the callback evolves, `NoiseContext` is the hardware-error
/// context it evolves the state under.  Both handles belong to the C
/// caller; `NoiseContext` frees neither, and the `'a` lifetime ties it to
/// the call in the same way [`StateView`]'s does.
///
/// On the ideal path both pointers are null.  The two apply verbs are then
/// no-ops, which is the point: one circuit body serves the ideal and the
/// noisy path, with the error channels written where the gates are and the
/// decision of whether to run them left to the caller.
///
/// ```no_run
/// use moonlab::vqe::CustomAnsatz;
///
/// // Identical body on both paths -- apply_* does nothing when ideal.
/// let ansatz = CustomAnsatz::new(2, 4, |view, params, noise| {
///     for q in 0..2 {
///         view.ry(q, params[2 * q]);
///         noise.apply_single_qubit(view, q);
///         view.rz(q, params[2 * q + 1]);
///         noise.apply_single_qubit(view, q);
///     }
///     view.cnot(0, 1);
///     noise.apply_two_qubit(view, 0, 1);
///     Ok(())
/// }).unwrap();
/// ```
#[derive(Debug)]
pub struct NoiseContext<'a> {
    /// Borrowed noise model, or null on the ideal path.
    noise: *const ffi::noise_model_t,
    /// Borrowed entropy source, or null on the ideal path.
    entropy: *mut ffi::quantum_entropy_ctx_t,
    /// Ties the handles to the callback invocation that produced them.
    _marker: PhantomData<&'a mut ffi::noise_model_t>,
}

impl NoiseContext<'_> {
    /// Wrap the borrowed `(noise, entropy)` pair for the duration of `'a`.
    ///
    /// # Safety
    ///
    /// Either pointer may be null (the ideal path).  When non-null they
    /// must point at live objects that stay live and unaliased for all of
    /// `'a`, and `'a` must not outlive the C call that lent them.
    pub(crate) unsafe fn from_raw(
        noise: *const ffi::noise_model_t,
        entropy: *mut ffi::quantum_entropy_ctx_t,
    ) -> Self {
        Self {
            noise,
            entropy,
            _marker: PhantomData,
        }
    }

    /// Whether a noise model is attached.
    ///
    /// `false` on the ideal path, where both apply verbs are no-ops.  A
    /// circuit never has to branch on this -- calling the apply verbs
    /// unconditionally is correct -- but it is available for a circuit
    /// that wants to skip work or report which path it is on.
    #[inline]
    pub const fn is_noisy(&self) -> bool {
        !self.noise.is_null()
    }

    /// Apply the model's single-qubit error channels to `qubit`.
    ///
    /// Exactly the composition the built-in noisy ansaetze apply after
    /// every single-qubit gate: depolarizing, amplitude damping (T1) and
    /// phase damping (T2), each gated on its rate.  No-op when the model
    /// is absent or disabled, and when `qubit` is out of range.
    pub fn apply_single_qubit(&self, state: &mut StateView<'_>, qubit: usize) {
        if qubit >= state.num_qubits() {
            return;
        }
        unsafe {
            ffi::vqe_apply_single_qubit_noise(
                state.as_ptr(),
                qubit as i32,
                self.noise,
                self.entropy,
            );
        }
    }

    /// Apply the model's two-qubit error channels to the gate pair
    /// `(q1, q2)`.
    ///
    /// The counterpart of [`apply_single_qubit`](Self::apply_single_qubit)
    /// for entangling gates.  No-op when the model is absent or disabled,
    /// and when either qubit is out of range.
    pub fn apply_two_qubit(&self, state: &mut StateView<'_>, q1: usize, q2: usize) {
        if q1 >= state.num_qubits() || q2 >= state.num_qubits() {
            return;
        }
        unsafe {
            ffi::vqe_apply_two_qubit_noise(
                state.as_ptr(),
                q1 as i32,
                q2 as i32,
                self.noise,
                self.entropy,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_state() {
        let state = QuantumState::new(3).unwrap();
        assert_eq!(state.num_qubits(), 3);
        assert_eq!(state.state_dim(), 8);
    }

    #[test]
    fn test_invalid_qubits() {
        assert!(QuantumState::new(0).is_err());
        assert!(QuantumState::new(33).is_err());
    }

    #[test]
    fn test_initial_state() {
        let state = QuantumState::new(2).unwrap();
        let probs = state.probabilities();

        // Initial state is |00⟩
        assert!((probs[0] - 1.0).abs() < 1e-10);
        assert!(probs[1] < 1e-10);
        assert!(probs[2] < 1e-10);
        assert!(probs[3] < 1e-10);
    }

    #[test]
    fn test_hadamard() {
        let mut state = QuantumState::new(1).unwrap();
        state.h(0);

        let probs = state.probabilities();
        // Should be 50/50 superposition
        assert!((probs[0] - 0.5).abs() < 1e-10);
        assert!((probs[1] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_bell_state() {
        let mut state = QuantumState::new(2).unwrap();
        state.h(0).cnot(0, 1);

        let probs = state.probabilities();
        // Bell state: 50% |00⟩, 50% |11⟩
        assert!((probs[0] - 0.5).abs() < 1e-10);
        assert!(probs[1] < 1e-10);
        assert!(probs[2] < 1e-10);
        assert!((probs[3] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_ghz_state() {
        let mut state = QuantumState::new(3).unwrap();
        state.h(0).cnot(0, 1).cnot(0, 2);

        let probs = state.probabilities();
        // GHZ: 50% |000⟩, 50% |111⟩
        assert!((probs[0] - 0.5).abs() < 1e-10);
        assert!((probs[7] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_entanglement_entropy() {
        let mut state = QuantumState::new(2).unwrap();

        // Product state has zero entanglement
        let entropy_product = state.entanglement_entropy(&[0]).unwrap();
        assert!(entropy_product < 1e-10);

        // Bell state has maximal entanglement
        state.h(0).cnot(0, 1);
        let entropy_bell = state.entanglement_entropy(&[0]).unwrap();
        assert!(entropy_bell > 0.6); // ln(2) ≈ 0.693
    }

    #[test]
    fn test_method_chaining() {
        let mut state = QuantumState::new(4).unwrap();

        // Should compile and work with chaining
        state
            .h(0)
            .h(1)
            .cnot(0, 2)
            .cnot(1, 3)
            .rz(2, std::f64::consts::PI / 4.0)
            .reset()
            .x(0);

        let probs = state.probabilities();
        // After reset and X(0), state is |0001⟩
        assert!((probs[1] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_clone() {
        let mut state = QuantumState::new(2).unwrap();
        state.h(0).cnot(0, 1);

        let cloned = state.clone();

        // Cloned state should have same probabilities
        let orig_probs = state.probabilities();
        let clone_probs = cloned.probabilities();

        for i in 0..4 {
            assert!((orig_probs[i] - clone_probs[i]).abs() < 1e-10);
        }
    }

    /// The macro-shared surface really is shared: a view over a state the
    /// test owns drives the same gates and reads back the same numbers,
    /// and the state survives the view being dropped -- a `Drop` impl on
    /// `StateView` would have freed it here.
    #[test]
    fn state_view_shares_the_gate_surface_and_frees_nothing() {
        let mut owned = QuantumState::new(2).unwrap();
        let ptr = owned.as_ptr();

        {
            let mut view = unsafe { StateView::from_raw(ptr, 2) };
            assert_eq!(view.num_qubits(), 2);
            assert_eq!(view.state_dim(), 4);
            view.h(0).cnot(0, 1);
            assert!((view.correlation_zz(0, 1).unwrap() - 1.0).abs() < 1e-10);
            assert!(view.entanglement_entropy(&[0]).unwrap() > 0.6);
            assert!(view.expectation_z(0).unwrap().abs() < 1e-10);
            assert!(view.prob_zero(0).unwrap() > 0.49);
            assert!((view.purity() - 1.0).abs() < 1e-9);
            assert_eq!(view.amplitudes().len(), 4);
        } // view drops here; the state must be untouched

        let probs = owned.probabilities();
        assert!((probs[0] - 0.5).abs() < 1e-10);
        assert!((probs[3] - 0.5).abs() < 1e-10);

        // Still usable through the owner, which is what "borrows, never
        // frees" has to mean in practice.
        owned.reset().x(0);
        assert!((owned.probabilities()[1] - 1.0).abs() < 1e-10);
    }

    /// Out-of-range qubits are rejected by a view exactly as they are by
    /// an owned state -- the checks live in the shared macro.
    #[test]
    fn state_view_rejects_out_of_range_qubits() {
        let owned = QuantumState::new(2).unwrap();
        let view = unsafe { StateView::from_raw(owned.as_ptr(), 2) };
        assert!(view.expectation_z(5).is_err());
        assert!(view.prob_one(2).is_err());
        assert!(view.entanglement_entropy(&[0, 7]).is_err());
    }

    /// A `NoiseContext` with no model attached reports the ideal path and
    /// leaves the state alone.
    #[test]
    fn ideal_noise_context_is_inert() {
        let owned = QuantumState::new(2).unwrap();
        let mut view = unsafe { StateView::from_raw(owned.as_ptr(), 2) };
        view.h(0).cnot(0, 1);
        let before = view.probabilities();

        let ctx = unsafe { NoiseContext::from_raw(std::ptr::null(), std::ptr::null_mut()) };
        assert!(!ctx.is_noisy());
        ctx.apply_single_qubit(&mut view, 0);
        ctx.apply_two_qubit(&mut view, 0, 1);
        // Out-of-range indices are dropped rather than handed to C.
        ctx.apply_single_qubit(&mut view, 9);
        ctx.apply_two_qubit(&mut view, 0, 9);

        for (a, b) in before.iter().zip(view.probabilities().iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }
}
