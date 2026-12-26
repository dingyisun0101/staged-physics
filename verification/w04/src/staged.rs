//! Public typed radial transition under the three placement policies.
use super::{
    BATCH, CartesianSpace, DT, Engine, Grant, Input, K, LinearSpring, Output, PERIOD, RADIUS,
    Result,
};
use staged_physics::{
    Axis, Dimensionless, Masses, Model, ParticleFields, Positions, RungeKutta4, SimulationTime,
    Velocities,
    compute::{Automatic, Cpu, Gpu, Inputs, Measurement, Required, Run},
};

pub(super) struct Prepared {
    x: Positions<Dimensionless>,
    v: Velocities<Dimensionless>,
    time: SimulationTime<Dimensionless>,
    kinetic: Measurement<f64>,
    run: Run,
    dispatch: super::cost::Dispatch,
    provider: &'static str,
    costs: Option<[u128; 2]>,
    cpu_costs: Option<[u128; 2]>,
}

impl Prepared {
    pub(super) fn new(input: Input, mode: &str, cost: Grant) -> Result<Self> {
        let manifest = staged_physics::compute::Executor::manifest(
            &staged_physics::compute::ExecutionContext::declare(),
        );
        let model = Model::resolve(manifest, Dimensionless)?;
        let sites = Axis::with_length(input.x.len())?;
        let components = Axis::with_length(2)?;
        let mut x = Positions::declare(&model, &sites, &components)?;
        let mut v = Velocities::declare(&model, &sites, &components)?;
        let m = Masses::declare(&model, &sites)?;
        let mut time = SimulationTime::declare(&model)?;
        let mut fields = ParticleFields::<_, 2>::new(&mut x, &mut v, &m)?;
        let kinetic = fields.kinetic_energy();
        let law = LinearSpring::new(K)?.within(CartesianSpace::periodic([PERIOD; 2])?, RADIUS)?;
        let step = fields
            .radial_dynamics(&mut time, law)
            .integrate(RungeKutta4, DT)?;
        let selection = match mode {
            "cpu" | "pool" | "cpu-auto" | "shared2" | "shared3" | "shared4" => Required(Cpu),
            "gpu" => Required(Gpu),
            "automatic" => Automatic,
            _ => unreachable!(),
        };
        let granted = cost.capacity();
        let context = cost
            .context(mode, Gpu, "cuda-particle-rk4")?
            .select_device(selection);
        let plan = manifest
            .program()
            .transition(step)
            .retain(&kinetic)
            .prepare(&context)?;
        let mut inputs = Inputs::new();
        x.bind(&mut inputs, input.x.into_flattened())?;
        v.bind(&mut inputs, input.v.into_flattened())?;
        m.bind(&mut inputs, input.masses)?;
        time.bind(&mut inputs, 0.)?;
        let provider = plan.provider();
        let costs = plan.projected_costs();
        let cpu_costs = plan.projected_cpu_costs();
        let dispatch = super::cost::Dispatch::checked(&plan, mode, granted)?;
        let run = plan.instantiate(inputs)?;
        Ok(Self {
            x,
            v,
            time,
            kinetic,
            run,
            provider,
            dispatch,
            costs,
            cpu_costs,
        })
    }
}

impl Engine for Prepared {
    fn dispatch(&mut self) -> super::cost::Dispatch {
        std::mem::take(&mut self.dispatch)
    }
    fn cpu_costs(&self) -> Option<[u128; 2]> {
        self.cpu_costs
    }
    fn costs(&self) -> Option<[u128; 2]> {
        self.costs
    }
    fn provider(&self) -> &'static str {
        self.provider
    }
    fn batch(&mut self) -> Result<()> {
        Ok(self.run.execute_steps(BATCH)?)
    }
    fn energy(&mut self) -> Result<f64> {
        Ok(self.run.observe(&self.kinetic)?)
    }
    fn finish(self: Box<Self>) -> Result<Output> {
        Ok(Output {
            x: self.run.observe(self.x.field())?,
            v: self.run.observe(self.v.field())?,
            time: self.run.observe(self.time.field())?[0],
            completed: self.run.completed_steps(),
        })
    }
}
