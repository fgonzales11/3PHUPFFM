import { expect, test } from "vitest";
import { sortRows, type Row } from "../src/app/table.ts";

const rows: Row[] = [["bus 10", 2], ["bus 9", null], ["Bus 1", -3], ["bus 2", 10]].map((cells) => ({ id: String(cells[0]), cells }));
const ids = (column: number, descending: boolean) => sortRows(rows, column, descending).map((row) => row.id);

test("numbers by value, with missing values last either way", () => {
  expect(ids(1, false)).toEqual(["Bus 1", "bus 10", "bus 2", "bus 9"]);
  expect(ids(1, true)).toEqual(["bus 2", "bus 10", "Bus 1", "bus 9"]);
});

test("numbers inside names count as numbers", () => {
  expect(ids(0, false)).toEqual(["Bus 1", "bus 2", "bus 9", "bus 10"]);
});

test("equal rows keep their order, and the source is not changed", () => {
  const same: Row[] = ["a", "b", "c"].map((id) => ({ id, cells: [1] }));
  expect(sortRows(same, 0, true).map((row) => row.id)).toEqual(["a", "b", "c"]);
  expect(rows[0]!.id).toBe("bus 10");
});
