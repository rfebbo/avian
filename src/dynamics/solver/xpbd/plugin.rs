use core::cmp::Ordering;

use super::joints::*;
use crate::{
    dynamics::{
        joints::EntityConstraint,
        solver::{
            SolverConfig,
            schedule::SubstepSolverSystems,
            solver_body::{SolverBodies, SolverBody, SolverBodyIndex, SolverBodyInertia},
            xpbd::{XpbdConstraint, XpbdConstraintSolverData},
        },
    },
    prelude::*,
};
use bevy::{ecs::component::Mutable, prelude::*};

/// A plugin for a joint solver using Extended Position-Based Dynamics (XPBD).
pub struct XpbdSolverPlugin;

impl Plugin for XpbdSolverPlugin {
    fn build(&self, app: &mut App) {
        app.register_type::<XpbdVelocityProjection>();

        app.register_required_components::<FixedJoint, FixedJointSolverData>();
        app.register_required_components::<RevoluteJoint, RevoluteJointSolverData>();
        #[cfg(feature = "3d")]
        app.register_required_components::<SphericalJoint, SphericalJointSolverData>();
        app.register_required_components::<PrismaticJoint, PrismaticJointSolverData>();
        app.register_required_components::<DistanceJoint, DistanceJointSolverData>();

        app.init_resource::<XpbdJointGroups<FixedJoint>>();
        app.init_resource::<XpbdJointGroups<RevoluteJoint>>();
        #[cfg(feature = "3d")]
        app.init_resource::<XpbdJointGroups<SphericalJoint>>();
        app.init_resource::<XpbdJointGroups<PrismaticJoint>>();
        app.init_resource::<XpbdJointGroups<DistanceJoint>>();

        // Configure scheduling.
        app.configure_sets(
            SubstepSchedule,
            (
                XpbdSolverSystems::SolveConstraints,
                XpbdSolverSystems::SolveUserConstraints,
                XpbdSolverSystems::VelocityProjection,
            )
                .chain()
                .after(SubstepSolverSystems::Relax)
                .before(SubstepSolverSystems::Damping),
        );

        // Prepare joints before the substepping loop. Each joint type's systems run only while a joint of that type
        // exists (place-99: a world of no prismatic or distance joints ran their empty systems every substep).
        app.add_systems(
            PhysicsSchedule,
            (
                prepare_xpbd_joint::<FixedJoint>.run_if(any_with_component::<FixedJoint>),
                prepare_xpbd_joint::<RevoluteJoint>.run_if(any_with_component::<RevoluteJoint>),
                #[cfg(feature = "3d")]
                prepare_xpbd_joint::<SphericalJoint>.run_if(any_with_component::<SphericalJoint>),
                prepare_xpbd_joint::<PrismaticJoint>.run_if(any_with_component::<PrismaticJoint>),
                prepare_xpbd_joint::<DistanceJoint>.run_if(any_with_component::<DistanceJoint>),
                #[cfg(feature = "3d")]
                super::joints::velocity_weld::prepare_velocity_welds
                    .run_if(any_with_component::<SolveWithContacts>),
            )
                .chain()
                .in_set(SolverSystems::PrepareJoints),
        );

        // Warm start motor constraints.
        // These are chained to avoid ambiguity, and marked ambiguous_with the contact
        // warm start since motor and contact warm starting are independent operations
        // that both add to body velocities.
        app.add_systems(
            SubstepSchedule,
            (
                warm_start_xpbd_motors::<RevoluteJoint>.run_if(any_with_component::<RevoluteJoint>),
                warm_start_xpbd_motors::<PrismaticJoint>.run_if(any_with_component::<PrismaticJoint>),
            )
                .chain()
                .ambiguous_with_all()
                .in_set(SubstepSolverSystems::WarmStart),
        );

        // Solve joints with XPBD.
        app.add_systems(
            SubstepSchedule,
            (
                store_pre_solve_deltas,
                solve_xpbd_joint::<FixedJoint>.run_if(any_with_component::<FixedJoint>),
                solve_xpbd_joint::<RevoluteJoint>.run_if(any_with_component::<RevoluteJoint>),
                #[cfg(feature = "3d")]
                solve_xpbd_joint::<SphericalJoint>.run_if(any_with_component::<SphericalJoint>),
                solve_xpbd_joint::<PrismaticJoint>.run_if(any_with_component::<PrismaticJoint>),
                solve_xpbd_joint::<DistanceJoint>.run_if(any_with_component::<DistanceJoint>),
            )
                .chain()
                .in_set(XpbdSolverSystems::SolveConstraints),
        );

        // Perform XPBD velocity updates after constraint solving.
        app.add_systems(
            SubstepSchedule,
            (project_linear_velocity, project_angular_velocity)
                .chain()
                .in_set(XpbdSolverSystems::VelocityProjection),
        );

        // Write back the forces applied by the XPBD joints.
        app.add_systems(
            PhysicsSchedule,
            (
                writeback_joint_forces::<FixedJoint>.run_if(any_with_component::<FixedJoint>),
                writeback_joint_forces::<RevoluteJoint>.run_if(any_with_component::<RevoluteJoint>),
                #[cfg(feature = "3d")]
                writeback_joint_forces::<SphericalJoint>.run_if(any_with_component::<SphericalJoint>),
                writeback_joint_forces::<PrismaticJoint>.run_if(any_with_component::<PrismaticJoint>),
                writeback_joint_forces::<DistanceJoint>.run_if(any_with_component::<DistanceJoint>),
                #[cfg(feature = "3d")]
                super::joints::velocity_weld::write_velocity_weld_forces
                    .run_if(any_with_component::<SolveWithContacts>),
            )
                .chain()
                .in_set(SolverSystems::Finalize),
        );
    }
}

/// place-99: a [`SolveWithContacts`] joint is solved with the contacts (`velocity_weld`), not here.
#[cfg(feature = "3d")]
type NotWeldedWithContacts = Without<SolveWithContacts>;
#[cfg(feature = "2d")]
type NotWeldedWithContacts = ();

/// System sets for the XPBD constraint solver in the [`SubstepSchedule`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum XpbdSolverSystems {
    /// Solves constraints using Extended Position-Based Dynamics (XPBD).
    SolveConstraints,
    /// A system set for user constraints.
    SolveUserConstraints,
    /// Performs velocity updates after XPBD constraint solving.
    VelocityProjection,
}

/// A marker component for [rigid bodies](RigidBody) whose velocities should be projected
/// from the position corrections applied by XPBD constraints.
///
/// The XPBD solver only stores pre-solve deltas and projects velocities for bodies with this
/// component, so bodies that no XPBD constraint touches are skipped entirely.
///
/// This is inserted and removed automatically for the bodies of joints in the [`JointGraph`].
/// If you implement a [custom XPBD constraint](crate::dynamics::solver::xpbd#custom-constraints)
/// that is not registered in the joint graph, insert this component on the participating bodies
/// yourself, or the constraint will have no effect on their velocities.
///
/// [`JointGraph`]: crate::dynamics::joints::joint_graph::JointGraph
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq, Reflect)]
#[reflect(Component, Debug, Default, PartialEq)]
pub struct XpbdVelocityProjection;

/// place-99: **the joints of one type, grouped by the bodies they move** (2026-12-17), so that a group goes to a thread
/// when there are enough of them ([`JOINTS_PARALLEL_MIN`]). Joints that share no solver body do not affect each other,
/// and each group keeps the order the serial loop solves them in, so the result is the serial one. On place-99's server
/// benchmark with 256 cars (2,124 joints) the revolute joints' solve was 4.2 ms a frame, the largest part of the physics.
/// Built once a step, in [`prepare_xpbd_joint`].
#[derive(Resource)]
pub struct XpbdJointGroups<C> {
    /// Every joint, group after group, each group in the serial loop's order.
    pub order: Vec<Entity>,
    /// Each group's range in `order`.
    pub ranges: Vec<(u32, u32)>,
    /// The groups dealt to the threads, heaviest first (`constraint_graph::deal`).
    pub batches: Vec<Vec<u32>>,
    /// Whether this step's joints of the type are solved a batch to a thread.
    pub parallel: bool,
    _marker: core::marker::PhantomData<fn() -> C>,
}

impl<C> Default for XpbdJointGroups<C> {
    fn default() -> Self {
        Self { order: Vec::new(), ranges: Vec::new(), batches: Vec::new(), parallel: false, _marker: core::marker::PhantomData }
    }
}

/// place-99: the fewest joints of one type solved a group to a thread. A threaded pass costs about 30 us to start and
/// join on sixteen threads, and a joint about 130 ns to solve: under a few hundred, one thread is faster.
pub const JOINTS_PARALLEL_MIN: usize = 256;

impl<C> XpbdJointGroups<C> {
    /// Groups `joints` (entity and its two solver bodies, in the serial loop's order) by the bodies they share.
    fn build(&mut self, joints: &[(Entity, SolverBodyIndex, SolverBodyIndex)], allowed: bool) {
        self.order.clear();
        self.ranges.clear();
        self.batches.clear();
        self.parallel = false;
        #[cfg(feature = "parallel")]
        let threads = bevy::tasks::ComputeTaskPool::get().thread_num();
        #[cfg(not(feature = "parallel"))]
        let threads = 1;
        if !allowed || threads < 2 || joints.len() < JOINTS_PARALLEL_MIN {
            return;
        }
        let mut parent: bevy::platform::collections::HashMap<u32, u32> = Default::default();
        fn find(parent: &mut bevy::platform::collections::HashMap<u32, u32>, x: u32) -> u32 {
            let mut r = x;
            while let Some(&p) = parent.get(&r) {
                if p == r {
                    break;
                }
                r = p;
            }
            let mut y = x;
            while y != r {
                let p = parent[&y];
                parent.insert(y, r);
                y = p;
            }
            r
        }
        let valid = |i: SolverBodyIndex| i != SolverBodyIndex::INVALID;
        for &(_, a, b) in joints {
            for x in [a, b] {
                if valid(x) {
                    parent.entry(x.0).or_insert(x.0);
                }
            }
            if valid(a) && valid(b) {
                let (ra, rb) = (find(&mut parent, a.0), find(&mut parent, b.0));
                if ra != rb {
                    parent.insert(ra, rb);
                }
            }
        }
        let mut group_of_root: bevy::platform::collections::HashMap<u32, u32> = Default::default();
        let mut group: Vec<u32> = Vec::with_capacity(joints.len());
        let mut count: Vec<u32> = Vec::new();
        for &(_, a, b) in joints {
            let body = if valid(a) { Some(a.0) } else if valid(b) { Some(b.0) } else { None };
            let g = match body {
                None => {
                    count.push(0);
                    count.len() as u32 - 1
                }
                Some(body) => {
                    let r = find(&mut parent, body);
                    *group_of_root.entry(r).or_insert_with(|| {
                        count.push(0);
                        count.len() as u32 - 1
                    })
                }
            };
            count[g as usize] += 1;
            group.push(g);
        }
        let largest = count.iter().copied().max().unwrap_or(0) as usize;
        if count.len() < 2 || largest * 2 > joints.len() {
            return;
        }
        // A counting sort by group: stable, so each group keeps the serial order.
        let mut start = Vec::with_capacity(count.len());
        let mut at = 0u32;
        for &c in &count {
            start.push(at);
            self.ranges.push((at, at + c));
            at += c;
        }
        self.order.resize(joints.len(), Entity::PLACEHOLDER);
        for (k, &(e, _, _)) in joints.iter().enumerate() {
            let s = &mut start[group[k] as usize];
            self.order[*s as usize] = e;
            *s += 1;
        }
        self.batches = crate::dynamics::solver::constraint_graph::deal(&count, threads);
        self.parallel = self.batches.len() > 1;
    }

    /// Runs `f` on every joint of the type, a batch of groups to a thread (only when [`Self::parallel`]).
    #[cfg(feature = "parallel")]
    fn for_each_parallel(&self, f: impl Fn(Entity, &mut SolverBody, &mut SolverBody) + Send + Sync) {
        let f = &f;
        bevy::tasks::ComputeTaskPool::get().scope(|scope| {
            for batch in &self.batches {
                scope.spawn(async move {
                    let mut dummy1 = SolverBody::default();
                    let mut dummy2 = SolverBody::default();
                    for &g in batch {
                        let (a, b) = self.ranges[g as usize];
                        for &e in &self.order[a as usize..b as usize] {
                            f(e, &mut dummy1, &mut dummy2);
                        }
                    }
                });
            }
        });
    }
}

/// The two solver bodies of a joint and their inertias, a dummy for a body with none (static), and the one with the
/// lower dominance treated as static. `None` when both are the same body.
///
/// SAFETY: no other thread may be using either body (they are this joint's group's alone, or joints run serially).
#[inline]
unsafe fn joint_bodies<'a>(
    access: &'a crate::dynamics::solver::solver_body::SolverBodiesAccess<'_>,
    index1: SolverBodyIndex,
    index2: SolverBodyIndex,
    dummy1: &'a mut SolverBody,
    dummy2: &'a mut SolverBody,
) -> Option<([&'a mut SolverBody; 2], [&'a SolverBodyInertia; 2])> {
    if index1 == index2 {
        return None;
    }
    let (mut body1, mut inertia1) = (dummy1, &SolverBodyInertia::DUMMY);
    let (mut body2, mut inertia2) = (dummy2, &SolverBodyInertia::DUMMY);
    // SAFETY: the two jointed bodies are distinct, and the caller's.
    let (b1, b2) = unsafe { access.get_pair_unchecked_mut(index1, index2) };
    if let Some((body, inertia)) = b1 {
        body1 = body;
        inertia1 = inertia;
    }
    if let Some((body, inertia)) = b2 {
        body2 = body;
        inertia2 = inertia;
    }
    // If a body has a higher dominance, it is treated as a static or kinematic body.
    match (inertia1.dominance() - inertia2.dominance()).cmp(&0) {
        Ordering::Greater => inertia1 = &SolverBodyInertia::DUMMY,
        Ordering::Less => inertia2 = &SolverBodyInertia::DUMMY,
        _ => {}
    }
    Some(([body1, body2], [inertia1, inertia2]))
}

/// Iterates through the XPBD joints of a given type and prepares them; and groups them for the threads
/// ([`XpbdJointGroups`]).
pub fn prepare_xpbd_joint<
    C: Component<Mutability = Mutable> + EntityConstraint<2> + XpbdConstraint<2>,
>(
    bodies: Query<RigidBodyQueryReadOnly, Without<RigidBodyDisabled>>,
    mut joints: Query<(Entity, &mut C, &mut C::SolverData), (Without<RigidBody>, Without<JointDisabled>, NotWeldedWithContacts)>,
    index_query: Query<&SolverBodyIndex, Without<RigidBodyDisabled>>,
    // (Optional: a custom constraint using these systems without the resource is solved serially.)
    groups: Option<ResMut<XpbdJointGroups<C>>>,
    solver_config: Res<SolverConfig>,
) where
    C::SolverData: Component<Mutability = Mutable>,
{
    let mut listed: Vec<(Entity, SolverBodyIndex, SolverBodyIndex)> = Vec::new();
    let grouping = groups.is_some();
    for (entity, mut joint, mut solver_data) in &mut joints {
        // Clear the Lagrange multipliers.
        solver_data.clear_lagrange_multipliers();

        // Get components for entities
        if let Ok([body1, body2]) = bodies.get_many(joint.entities()) {
            joint.prepare([&body1, &body2], &mut solver_data);
        }
        if grouping {
            let [e1, e2] = joint.entities();
            let index = |e: Entity| index_query.get(e).copied().unwrap_or(SolverBodyIndex::INVALID);
            listed.push((entity, index(e1), index(e2)));
        }
    }
    if let Some(mut groups) = groups {
        groups.build(&listed, solver_config.solve_groups_in_parallel);
    }
}

/// Iterates through the XPBD joints of a given type and solves them.
pub fn solve_xpbd_joint<
    C: Component<Mutability = Mutable> + EntityConstraint<2> + XpbdConstraint<2>,
>(
    mut solver_bodies: ResMut<SolverBodies>,
    index_query: Query<&SolverBodyIndex, Without<RigidBodyDisabled>>,
    mut joints: Query<(&mut C, &mut C::SolverData), (Without<RigidBody>, Without<JointDisabled>, NotWeldedWithContacts)>,
    groups: Option<Res<XpbdJointGroups<C>>>,
    time: Res<Time>,
) where
    C::SolverData: Component<Mutability = Mutable>,
{
    let delta_secs = time.delta_secs();

    let access = solver_bodies.access();
    let index = |e: Entity| index_query.get(e).copied().unwrap_or(SolverBodyIndex::INVALID);

    #[cfg(feature = "parallel")]
    if let Some(groups) = groups.as_ref().filter(|g| g.parallel) {
        let joints = &joints;
        let access = &access;
        let index = &index;
        groups.for_each_parallel(|e, dummy1, dummy2| {
            // SAFETY: each joint is one task's alone, and a joint's entity is in one group only.
            let Ok((mut joint, mut solver_data)) = (unsafe { joints.get_unchecked(e) }) else { return };
            let [entity1, entity2] = joint.entities();
            // SAFETY: the joint's bodies are its group's, and the group this task's alone.
            let Some((bodies, inertias)) = (unsafe { joint_bodies(access, index(entity1), index(entity2), dummy1, dummy2) }) else { return };
            joint.solve(bodies, inertias, &mut solver_data, delta_secs);
        });
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = &groups;

    let mut dummy_body1 = SolverBody::default();
    let mut dummy_body2 = SolverBody::default();

    for (mut joint, mut solver_data) in &mut joints {
        let [entity1, entity2] = joint.entities();
        // SAFETY: joints are processed serially here.
        let Some((bodies, inertias)) = (unsafe { joint_bodies(&access, index(entity1), index(entity2), &mut dummy_body1, &mut dummy_body2) }) else { continue };
        joint.solve(bodies, inertias, &mut solver_data, delta_secs);
    }
}

/// Warm starts the motor constraints for joints of a given type.
///
/// This applies the motor impulses from the previous frame as velocity changes,
/// improving convergence for motors that need to maintain steady forces.
pub fn warm_start_xpbd_motors<
    C: Component<Mutability = Mutable> + EntityConstraint<2> + XpbdConstraint<2>,
>(
    mut solver_bodies: ResMut<SolverBodies>,
    index_query: Query<&SolverBodyIndex, Without<RigidBodyDisabled>>,
    mut joints: Query<(&C, &mut C::SolverData), (Without<RigidBody>, Without<JointDisabled>, NotWeldedWithContacts)>,
    groups: Option<Res<XpbdJointGroups<C>>>,
    time: Res<Time>,
    solver_config: Res<SolverConfig>,
) where
    C::SolverData: Component<Mutability = Mutable>,
{
    let delta_secs = time.delta_secs();
    let coefficient = solver_config.warm_start_coefficient;

    let access = solver_bodies.access();
    let index = |e: Entity| index_query.get(e).copied().unwrap_or(SolverBodyIndex::INVALID);

    // A motor's warm start is a few multiplies: threaded, its pass is mostly the threads' start and join, and it gained
    // nothing at 64 cars (about 450 revolute joints). Only past four times the solve's threshold.
    #[cfg(feature = "parallel")]
    if let Some(groups) = groups.as_ref().filter(|g| g.parallel && g.order.len() >= 4 * JOINTS_PARALLEL_MIN) {
        let joints = &joints;
        let access = &access;
        let index = &index;
        groups.for_each_parallel(|e, dummy1, dummy2| {
            // SAFETY: each joint is one task's alone, and a joint's entity is in one group only.
            let Ok((joint, mut solver_data)) = (unsafe { joints.get_unchecked(e) }) else { return };
            let [entity1, entity2] = joint.entities();
            // SAFETY: the joint's bodies are its group's, and the group this task's alone.
            let Some((bodies, inertias)) = (unsafe { joint_bodies(access, index(entity1), index(entity2), dummy1, dummy2) }) else { return };
            joint.warm_start_motors(bodies, inertias, &mut solver_data, delta_secs, coefficient);
        });
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = &groups;

    let mut dummy_body1 = SolverBody::default();
    let mut dummy_body2 = SolverBody::default();

    for (joint, mut solver_data) in &mut joints {
        let [entity1, entity2] = joint.entities();
        // SAFETY: joints are processed serially here.
        let Some((bodies, inertias)) = (unsafe { joint_bodies(&access, index(entity1), index(entity2), &mut dummy_body1, &mut dummy_body2) }) else { continue };
        joint.warm_start_motors(bodies, inertias, &mut solver_data, delta_secs, coefficient);
    }
}

/// Stores the delta position and rotation of each body before XPBD constraints are solved.
fn store_pre_solve_deltas(
    solver_bodies: Res<SolverBodies>,
    mut query: Query<
        (
            &SolverBodyIndex,
            &mut PreSolveDeltaPosition,
            &mut PreSolveDeltaRotation,
        ),
        (With<XpbdVelocityProjection>, Without<RigidBodyDisabled>),
    >,
) {
    for (index, mut pre_solve_delta_position, mut pre_solve_delta_rotation) in &mut query {
        let Some(body) = solver_bodies.get(*index) else {
            continue;
        };
        pre_solve_delta_position.0 = body.delta_position;
        pre_solve_delta_rotation.0 = body.delta_rotation;
    }
}

/// Updates the linear velocity of all dynamic bodies based on the change in position from the XPBD solver.
fn project_linear_velocity(
    mut solver_bodies: ResMut<SolverBodies>,
    bodies: Query<
        (&SolverBodyIndex, &PreSolveDeltaPosition),
        (With<XpbdVelocityProjection>, RigidBodyActiveFilter),
    >,
    time: Res<Time>,
) {
    let delta_secs = time.delta_secs();

    let access = solver_bodies.access();

    for (index, pre_solve_delta_pos) in &bodies {
        // SAFETY: Each entity has a unique solver body index, so the accessed bodies are disjoint.
        let body = unsafe { access.body_unchecked_mut(*index) };
        // v = (x - x_prev) / h
        let new_lin_vel = (body.delta_position - pre_solve_delta_pos.0) / delta_secs;
        body.linear_velocity += new_lin_vel;
    }
}

/// Updates the angular velocity of all dynamic bodies based on the change in rotation from the XPBD solver.
#[cfg(feature = "2d")]
fn project_angular_velocity(
    mut solver_bodies: ResMut<SolverBodies>,
    bodies: Query<
        (&SolverBodyIndex, &PreSolveDeltaRotation),
        (With<XpbdVelocityProjection>, RigidBodyActiveFilter),
    >,
    time: Res<Time>,
) {
    let delta_secs = time.delta_secs();

    let access = solver_bodies.access();

    for (index, pre_solve_delta_rot) in &bodies {
        // SAFETY: Each entity has a unique solver body index, so the accessed bodies are disjoint.
        let body = unsafe { access.body_unchecked_mut(*index) };
        let new_ang_vel = pre_solve_delta_rot.angle_to(body.delta_rotation) / delta_secs;
        body.angular_velocity += new_ang_vel;
    }
}

/// Updates the angular velocity of all dynamic bodies based on the change in rotation from the XPBD solver.
#[cfg(feature = "3d")]
fn project_angular_velocity(
    mut solver_bodies: ResMut<SolverBodies>,
    bodies: Query<
        (&SolverBodyIndex, &PreSolveDeltaRotation),
        (With<XpbdVelocityProjection>, RigidBodyActiveFilter),
    >,
    time: Res<Time>,
) {
    let delta_secs = time.delta_secs();

    let access = solver_bodies.access();

    for (index, pre_solve_delta_rot) in &bodies {
        // SAFETY: Each entity has a unique solver body index, so the accessed bodies are disjoint.
        let body = unsafe { access.body_unchecked_mut(*index) };
        let delta_rot = body.delta_rotation.mul_quat(pre_solve_delta_rot.inverse());

        let mut new_ang_vel = 2.0 * delta_rot.xyz() / delta_secs;

        if delta_rot.w < 0.0 {
            new_ang_vel = -new_ang_vel;
        }

        body.angular_velocity += new_ang_vel;
    }
}

fn writeback_joint_forces<C: Component + EntityConstraint<2> + XpbdConstraint<2>>(
    mut joints: Query<(&C::SolverData, &mut JointForces), NotWeldedWithContacts>,
    time: Res<Time>,
    substep_count: Res<SubstepCount>,
) where
    C::SolverData: Component<Mutability = Mutable>,
{
    let delta_secs = time.delta_secs();

    // Detailed Rigid Body Simulation with Extended Position Based Dynamics by Müller et al.
    // states that  `f = λ * n / h²`. However, with substepping, it seems that we need to accumulate
    // Lagrange multipliers across substeps, and use the formula `f = λ * n / dt^2 * substep_count`.
    let rhs = (delta_secs * delta_secs).recip_or_zero() * substep_count.0 as f32;

    for (solver_data, mut forces) in &mut joints {
        forces.set_force(solver_data.total_position_lagrange() * rhs);
        forces.set_torque(solver_data.total_rotation_lagrange() * rhs);
        forces.set_motor_force(solver_data.total_motor_lagrange() * rhs);
    }
}
