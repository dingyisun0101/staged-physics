//! Public typed network transition under the three placement policies.
use super::{
    BATCH, CartesianSpace, DT, Engine, Grant, Input, K, LINK, LinearSpring, Output, PERIOD, RADIUS,
    RULE, Result, TransferCost, kick, slots,
};
use staged_physics::{
    Axis, Dimensionless, Masses, Model, ParticleFields, Positions, RungeKutta4, SimulationTime,
    SpringNetwork, Velocities,
    compute::{Automatic, Cpu, Field, HostExchange, Inputs, Measurement, Mixed, Required, Run},
};

pub(super) struct Prepared {
    x: Positions<Dimensionless>,
    v: Velocities<Dimensionless>,
    time: SimulationTime<Dimensionless>,
    kinetic: Measurement<f64>,
    ids: Field<u64>,
    run: Run,
    dispatch: super::cost::Dispatch,
    provider: &'static str,
    costs: Option<[u128; 2]>,
    cpu_costs: Option<[u128; 2]>,
}

impl Prepared {
    pub(super) fn new(
        input: Input,
        mode: &str,
        cost: Grant,
        traffic: TransferCost,
    ) -> Result<Self> {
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
        let n = input.x.len();
        let network = SpringNetwork::new(
            law,
            LinearSpring::new(LINK)?,
            [0.5, 0.75],
            RULE,
            slots(n),
            vec![1; n],
        )?
        .with_impulses(kick(-1. / 64.), kick(1. / 64.))?;
        let len = network.state_len();
        let mut ids = manifest.field(staged_physics::compute::Counter, [len])?;
        let step = fields
            .connected_dynamics(&mut time, &mut ids, network)
            .integrate(RungeKutta4, DT)?;
        let selection = match mode {
            "cpu" | "pool" | "cpu-auto" | "shared2" | "shared3" | "shared4" => Required(Cpu),
            "mixed" => Required(Mixed),
            "automatic" => Automatic,
            _ => unreachable!(),
        };
        let granted = cost.capacity();
        let context = cost
            .context(mode, Mixed, "cuda-rk4-host-connections")?
            .with_transfer_cost(traffic)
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
        inputs.bind(&ids, vec![0; len])?;
        let provider = plan.provider();
        let costs = plan.projected_costs();
        let cpu_costs = plan.projected_cpu_costs();
        let dispatch = super::cost::Dispatch::checked(&plan, mode, granted)?;
        let expected = if provider == "cuda-rk4-host-connections" {
            Some(HostExchange {
                download_bytes: 16 * n + 8,
                upload_bytes: 16 * n + 4 * (n + 1 + 2 * (len - 1)),
                synchronizations: 2,
            })
        } else {
            None
        };
        if plan.host_exchange() != expected {
            return Err("incorrect placement exchange".into());
        }
        let run = plan.instantiate(inputs)?;
        Ok(Self {
            x,
            v,
            time,
            kinetic,
            ids,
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
    fn observe(&mut self) -> Result<(f64, Vec<u64>)> {
        Ok((
            self.run.observe(&self.kinetic)?,
            self.run.observe(&self.ids)?,
        ))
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
