/*
 * CONRAD is developed as an Open Source project under the GNU General Public License (GPL).
 */
package edu.stanford.rsl.tutorial.test;

import static org.junit.Assert.assertEquals;

import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Random;

import org.junit.Test;

import com.jogamp.opencl.CLBuffer;
import com.jogamp.opencl.CLContext;
import com.jogamp.opencl.CLDevice;
import com.jogamp.opencl.CLMemory.Mem;
import com.jogamp.opencl.CLPlatform;

import edu.stanford.rsl.conrad.geometry.shapes.simple.PointND;
import edu.stanford.rsl.conrad.geometry.splines.MotionDefectTimeVariantSurfaceBSpline;
import edu.stanford.rsl.conrad.geometry.splines.SurfaceBSpline;
import edu.stanford.rsl.conrad.geometry.splines.SurfaceUniformCubicBSpline;
import edu.stanford.rsl.conrad.geometry.splines.TimeVariantSurfaceBSpline;
import edu.stanford.rsl.conrad.opencl.OpenCLEvaluatable;
import edu.stanford.rsl.conrad.opencl.OpenCLUtil;
import edu.stanford.rsl.conrad.opencl.shapes.OpenCLTextureTimeVariantSurfaceBSpline;
import edu.stanford.rsl.conrad.opencl.shapes.OpenCLTimeVariantSurfaceBSpline;
import edu.stanford.rsl.conrad.utils.Configuration;

/**
 * Scene time t in [0,1] has to map linearly to the states 0 ... n-1 of a time variant spline,
 * and the CPU and OpenCL implementations have to agree.
 */
public class TimeVariantSplineTimingTest {

	private static final int STATES = 27, U = 9, V = 8;

	/** Surface with random shape; x moves by one unit per state, plus optional random motion. */
	private static ArrayList<SurfaceBSpline> states(double jitter) {
		Random random = new Random(1);
		double[][] base = new double[U * V][3];
		for (double[] p : base) for (int d = 0; d < 3; d++) p[d] = 10 * random.nextDouble();
		ArrayList<SurfaceBSpline> list = new ArrayList<SurfaceBSpline>();
		for (int s = 0; s < STATES; s++) {
			ArrayList<PointND> points = new ArrayList<PointND>();
			for (double[] p : base)
				points.add(new PointND(p[0] + s + jitter * random.nextDouble(), p[1] + jitter * random.nextDouble(), p[2]));
			list.add(new SurfaceUniformCubicBSpline("test", points, knots(U), knots(V)));
		}
		return list;
	}

	private static double[] knots(int n) {
		double[] k = new double[n + 4];
		for (int i = 0; i < k.length; i++) k[i] = Math.min(1, Math.max(0, (i - 3.0) / (n - 3.0)));
		return k;
	}

	private static void configure() {
		Configuration c = new Configuration();
		c.setRegistry(new HashMap<String, String>());
		Configuration.setGlobalConfiguration(c);
	}

	private static void assertLinearInTime(TimeVariantSurfaceBSpline spline) {
		for (int i = 0; i <= 52; i++) {
			double t = i / 52.0;
			double moved = spline.evaluate(0.4, 0.6, t).get(0) - spline.getSplines().get(0).evaluate(0.4, 0.6).get(0);
			assertEquals("state at t=" + t, t * (STATES - 1), moved, 1e-9);
		}
	}

	@Test
	public void timeMapsLinearlyToStates() {
		configure();
		assertLinearInTime(new TimeVariantSurfaceBSpline(states(0)));
	}

	@Test
	public void motionDefectUsesTheSameTime() {
		configure();
		PointND far = new PointND(1e6, 1e6, 1e6);
		assertLinearInTime(new MotionDefectTimeVariantSurfaceBSpline(states(0), far, far));
	}

	@Test
	public void endpointsAreTheFirstAndLastState() {
		configure();
		TimeVariantSurfaceBSpline spline = new TimeVariantSurfaceBSpline(states(3));
		for (int d = 0; d < 3; d++) {
			assertEquals(spline.getSplines().get(0).evaluate(0.3, 0.7).get(d), spline.evaluate(0.3, 0.7, 0).get(d), 1e-9);
			assertEquals(spline.getSplines().get(STATES - 1).evaluate(0.3, 0.7).get(d), spline.evaluate(0.3, 0.7, 1).get(d), 1e-9);
		}
	}

	@Test
	public void openCLAgreesWithCPU() {
		configure();
		CLContext context = CLContext.create(CLPlatform.getDefault().getMaxFlopsDevice());
		try {
			CLDevice device = context.getDevices()[0];
			TimeVariantSurfaceBSpline cpu = new TimeVariantSurfaceBSpline(states(3));
			compare(cpu, new OpenCLTimeVariantSurfaceBSpline(cpu, device), context, device, 1e-3);
			// texture interpolation has 8 bit weights
			compare(cpu, new OpenCLTextureTimeVariantSurfaceBSpline(cpu, device), context, device, 0.1);
		} finally {
			OpenCLUtil.releaseContext(context);
		}
	}

	private static void compare(TimeVariantSurfaceBSpline cpu, OpenCLEvaluatable gpu, CLContext context, CLDevice device, double tolerance) {
		int n = 500;
		Random random = new Random(2);
		CLBuffer<FloatBuffer> in = context.createFloatBuffer(3 * n, Mem.READ_ONLY);
		CLBuffer<FloatBuffer> out = context.createFloatBuffer(3 * n, Mem.READ_WRITE);
		for (int i = 0; i < 3 * n; i++) in.getBuffer().put(i < 3 ? 0 : i < 6 ? 1 : random.nextFloat());
		in.getBuffer().rewind();
		device.createCommandQueue().putWriteBuffer(in, true).finish().release();
		gpu.evaluate(in, out);
		device.createCommandQueue().putReadBuffer(out, true).finish().release();
		for (int i = 0; i < n; i++) {
			FloatBuffer s = in.getBuffer();
			PointND expected = cpu.evaluate(s.get(3 * i), s.get(3 * i + 1), s.get(3 * i + 2));
			for (int d = 0; d < 3; d++)
				assertEquals(gpu.getClass().getSimpleName() + " sample " + i, expected.get(d), out.getBuffer().get(3 * i + d), tolerance);
		}
	}
}
