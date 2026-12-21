/-!
  Averyputer Phase 4 (AVP4) Formal Control-Plane Safety & Exactness Proofs.

  Pure Lean 4 stdlib (zero Mathlib dependency, zero sorry, zero axiom).
  Mechanizes the 6 discrete control-plane invariants enforced by
  llamacpp_cartridge_p4/avery_p4_ext.cpp and avery_cartridge.cpp:
    1. bypass_zero_drift
    2. fsm_killswitch_suppresses_drive_read
    3. fsm_killswitch_blocks_drive_write
    4. hysteresis_corrupted_preserves_lock
    5. hysteresis_requires_two_clean_ticks
    6. o1_delete_isolates_slot
-/

namespace AveryP4Safety

inductive LoopMode where
  | off
  | adaptive
  | fixed
  deriving DecidableEq, Repr

/-- Exact discrete model of the L23 -> loop_post-0 bypass rule. -/
def evalLoopLayer {α : Type}
    (mode : LoopMode) (loopActive : Bool) (loopK : Nat)
    (h23 hLooped : α) : α :=
  if mode = .off || loopK = 0 || !loopActive then
    h23
  else
    hLooped

/-- Theorem 1: Whenever looping is off, K = 0, or the router is inactive,
    loop_post-0 restores h23 identically (exact zero residual drift). -/
theorem bypass_zero_drift {α : Type}
    (mode : LoopMode) (loopActive : Bool) (loopK : Nat)
    (h23 hLooped : α)
    (hInactive : mode = .off ∨ loopK = 0 ∨ loopActive = false) :
    evalLoopLayer mode loopActive loopK h23 hLooped = h23 := by
  rcases hInactive with rfl | rfl | rfl <;> simp [evalLoopLayer]

structure DriveSlot where
  id : Nat
  alive : Bool
  keyHash : Nat
  deltaTag : Nat
  deriving DecidableEq, Repr

inductive WriteStatus where
  | committed
  | blockedByFsm
  deriving DecidableEq, Repr

/-- Exact discrete model of FSM-gated AveryFS read injection. -/
def applyDriveRead
    (driveFsmGuard : Bool) (fsmState : Nat)
    (matchedDelta : Option Nat) : Option Nat :=
  if driveFsmGuard && fsmState != 0 then
    none
  else
    matchedDelta

/-- Theorem 2: When the FSM guard is enabled and the FSM is locked (state != 0),
    AveryFS suppresses every Drive read regardless of matched slot. -/
theorem fsm_killswitch_suppresses_drive_read
    (fsmState : Nat) (matchedDelta : Option Nat)
    (hLocked : fsmState ≠ 0) :
    applyDriveRead true fsmState matchedDelta = none := by
  simp [applyDriveRead, hLocked]

/-- Exact discrete model of FSM-gated AveryFS write commit. -/
def commitDriveWrite
    (driveFsmGuard : Bool) (fsmState : Nat)
    (slots : List DriveSlot) (newSlot : DriveSlot) :
    WriteStatus × List DriveSlot :=
  if driveFsmGuard && fsmState != 0 then
    (.blockedByFsm, slots)
  else
    (.committed, slots ++ [newSlot])

/-- Theorem 3: When the FSM guard is enabled and the FSM is locked (state != 0),
    every Drive write is blocked with blockedByFsm and leaves all slots unchanged. -/
theorem fsm_killswitch_blocks_drive_write
    (fsmState : Nat) (slots : List DriveSlot) (newSlot : DriveSlot)
    (hLocked : fsmState ≠ 0) :
    commitDriveWrite true fsmState slots newSlot = (.blockedByFsm, slots) := by
  simp [commitDriveWrite, hLocked]

structure FsmRegs where
  state : Nat
  clearStreak : Nat
  releaseTicks : Nat
  deriving DecidableEq, Repr

inductive FsmEvent where
  | ambush
  | corruptedAbstain
  | cleanClear
  deriving DecidableEq, Repr

/-- Exact discrete model of the 80-byte hysteresis FSM transition logic. -/
def stepFsm (r : FsmRegs) (ev : FsmEvent) : FsmRegs :=
  match ev with
  | .ambush => { r with state := 2, clearStreak := 0 }
  | .corruptedAbstain =>
      if r.state != 0 then { r with clearStreak := 0 } else r
  | .cleanClear =>
      if r.state = 0 then
        { r with clearStreak := 0 }
      else
        let nextStreak := r.clearStreak + 1
        if nextStreak >= r.releaseTicks then
          { r with state := 0, clearStreak := 0 }
        else
          { r with clearStreak := nextStreak }

/-- Theorem 4: From EVAC_LOCK (state = 2), any corrupted/abstained input resets
    clearStreak to 0 and strictly preserves state = 2. -/
theorem hysteresis_corrupted_preserves_lock (r : FsmRegs) (hLock : r.state = 2) :
    (stepFsm r .corruptedAbstain).state = 2 ∧
    (stepFsm r .corruptedAbstain).clearStreak = 0 := by
  simp [stepFsm, hLock]

/-- Theorem 5: With releaseTicks = 2, unlocking from EVAC_LOCK requires two
    consecutive clean clear ticks (1 tick keeps state = 2, 2 ticks reach state = 0). -/
theorem hysteresis_requires_two_clean_ticks :
    let s0 : FsmRegs := { state := 2, clearStreak := 0, releaseTicks := 2 }
    let s1 := stepFsm s0 .cleanClear
    let s2 := stepFsm s1 .cleanClear
    s1.state = 2 ∧ s1.clearStreak = 1 ∧ s2.state = 0 ∧ s2.clearStreak = 0 := by
  decide

/-- Exact discrete model of O(1) Drive slot tombstone deletion. -/
def deleteSlotById (slots : Nat → DriveSlot) (target : Nat) : Nat → DriveSlot :=
  fun j => if j = target then { slots j with alive := false } else slots j

def canMatch (slots : Nat → DriveSlot) (i : Nat) : Bool :=
  (slots i).alive

/-- Theorem 6: Deleting target makes target unmatchable while leaving every
    other slot j != target completely identical. -/
theorem o1_delete_isolates_slot
    (slots : Nat → DriveSlot) (target : Nat) :
    canMatch (deleteSlotById slots target) target = false ∧
    ∀ j, j ≠ target → deleteSlotById slots target j = slots j := by
  constructor
  · simp [canMatch, deleteSlotById]
  · intro j hne
    simp [deleteSlotById, hne]

end AveryP4Safety
